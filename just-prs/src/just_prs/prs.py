"""Core PRS computation engine: variant matching, dosage computation, weighted sum."""

from __future__ import annotations

import enum
import gc
import math
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import polars as pl
from eliot import log_message, start_action
from pydantic import BaseModel, Field


class PRSEngine(str, enum.Enum):
    """PRS computation engine selection."""
    POLARS = "polars"
    DUCKDB = "duckdb"


class GenotypeInputMode(str, enum.Enum):
    """How absent scoring loci should be interpreted."""
    AUTO = "auto"
    VARIANT_ONLY = "variant_only"
    ALL_SITES = "all_sites"
    PLINK_PRESENT_ONLY = "plink_present_only"


class ScoringContract(enum.StrEnum):
    """Which scoring contract an engine follows (see AGENTS.md, "Strict scoring contract").

    ``DEFAULT`` is the engines' documented behaviour. ``STRICT`` is just-dna-format's
    module contract: a missing genotype stays missing unless the caller proves the
    position callable, and nothing is filled from a frequency.
    """
    DEFAULT = "default"
    STRICT = "strict"

from just_prs.chip_coverage import Chip, chip_typed_positions
from just_prs.karyotype import (
    Karyotype,
    PAR_REGIONS,
    KaryotypeCall,
    XChromosomeCoding,
    ploidy_expr,
    resolve_karyotype,
)
from just_prs.models import PRSResult
from just_prs.strand import StrandFlips, apply_strand_flips, flips_for_score
from just_prs.scoring import (
    parquet_cache_is_readable,
    DEFAULT_CACHE_DIR,
    ensure_scoring_file,
    load_scoring,
    parse_scoring_file,
    read_scoring_header,
)
from just_prs.vcf import (
    BLOCKS_MARKER,
    VARIANT_ONLY_MARKER,
    allele_compatible_expr,
    biallelic_dosage_expr,
    biallelic_snv_record_expr,
    compute_dosage_expr,
    detect_genome_build,
    gt_allele_indices,
    gt_no_call_expr,
    read_genotypes,
)

# Restoration scope: which absent scoring positions may be hom-ref filled.
#   False  -> off (no filling)
#   True   -> the whole reference-allele universe (WGS; the universe index IS the set)
#   Chip   -> chip-typed positions (array; eligible = chip set ∩ universe)
#   Path / pl.DataFrame -> a custom (chrom,pos) set (embedder escape hatch)
RestorationScope = bool | Chip | Path | pl.DataFrame


# Columns the universe REF lookup is reduced to (and the order callers can rely on).
_UNIVERSE_COLUMNS = ("chrom", "pos", "ref", "ref_source")
# Sources of a place whose REF the panel did not give: it has no record there, or several REFs.
_NOT_A_PANEL_REF = ("fasta", "unresolved")


@dataclass(frozen=True)
class ReferenceUniverse:
    """A lazily-scanned reference-allele universe, resolved once and reused.

    The reference-allele universe is **catalog-wide and identical for every PGS
    ID** (~34M rows), so it is resolved once via :func:`prepare_reference_universe`
    and passed into ``compute_prs`` / ``compute_prs_duckdb`` / ``compute_prs_batch``
    via ``reference_universe=``. This is also the dependency-injection entry point:
    an embedder (e.g. just-dna-lite) can supply its own universe or subset.

    **The universe is never materialized in Python.** ``frame`` stays a
    ``LazyFrame`` and ``source_path`` is the parquet that the DuckDB engine joins
    with ``read_parquet``, so DuckDB streams (and spills) the REF set under its own
    memory limit instead of polars hashing 34M rows on the heap. Holding it as a
    ``DataFrame`` cost ~2.7 GB resident per worker and bought nothing: the DuckDB
    join of a 6.9M-variant score against the full universe runs in ~0.3 s.

    ``scope_frame`` is the optional small ``(chrom, pos)`` restriction (a chip's
    typed positions, or a custom set) applied as a SQL semi-join; ``scoped`` records
    that a restriction is in force. When ``scoped`` is False the whole universe is
    eligible (WGS).

    ``panel_rows_path`` is the per-row panel table (``just_prs.panel_rows``, #24): the REF
    of the panel record a curve used, for rows at a place whose records have several REFs,
    where the universe has none. With it the engines also know which rows no reference
    curve counted (``PRSResult.panel_score``); without it they cannot tell.
    """

    frame: pl.LazyFrame
    genome_build: str
    scoped: bool = False
    source_path: Path | None = None
    scope_frame: pl.LazyFrame | None = None
    panel_rows_path: Path | None = None

    @property
    def n_positions(self) -> int:
        """Eligible ``(chrom, pos)`` REF positions — a streaming count, not a collect."""
        return int(self.frame.select(pl.len()).collect().item())


_INJECTED_UNIVERSE_DIR: Path | None = None


def _sink_injected_universe(universe_lf: pl.LazyFrame) -> Path:
    """Stream an injected universe frame to a temp parquet for DuckDB to scan.

    An embedder may inject a ``DataFrame``/``LazyFrame`` rather than a path. The
    DuckDB engine needs a file to ``read_parquet``, and sinking keeps the promise
    that the catalog-wide REF set is never held in Python memory.
    """
    global _INJECTED_UNIVERSE_DIR
    if _INJECTED_UNIVERSE_DIR is None:
        _INJECTED_UNIVERSE_DIR = Path(tempfile.mkdtemp(prefix="just-prs-universe-"))
    path = _INJECTED_UNIVERSE_DIR / f"universe_{uuid.uuid4().hex}.parquet"
    universe_lf.sink_parquet(path)
    return path


def prepare_reference_universe(
    source: Path | str | pl.DataFrame | pl.LazyFrame,
    *,
    genome_build: str = "GRCh38",
    scope: pl.DataFrame | pl.LazyFrame | None = None,
    panel_rows: Path | str | None = None,
) -> ReferenceUniverse:
    """Resolve the reference-allele universe once into a lazy :class:`ReferenceUniverse`.

    Call this once before scoring many PGS IDs against the same sample, then pass
    the returned handle into ``compute_prs``/``compute_prs_duckdb``/
    ``compute_prs_batch`` (``reference_universe=``). Nothing is read here: the
    universe stays a ``LazyFrame`` over its parquet, and the DuckDB engine joins
    that parquet directly.

    Args:
        source: A path to the universe parquet, or an already-loaded
            ``pl.DataFrame``/``pl.LazyFrame`` (dependency-injection: an embedder may
            supply its own universe or subset). Must expose
            ``chrom, pos, ref, ref_source`` columns. A frame source is streamed to a
            temp parquet so DuckDB can scan it.
        genome_build: Build the universe is in — recorded on the handle for tracing.
        scope: Optional ``(chrom, pos)`` position set restricting the eligible REF
            set (chip ∩ universe). Accepts ``chrom`` or ``chr_norm``. Kept as a
            separate small frame and applied as a semi-join by the engine.
        panel_rows: The per-row panel table (``just_prs.panel_rows``). Left out, the
            build's table beside a ``source`` path is used when it is there; a frame
            source has none unless it is given.

    Returns:
        A :class:`ReferenceUniverse` over the eligible REF set.
    """
    source_path: Path | None = None
    panel_rows_path = Path(panel_rows) if panel_rows is not None else None
    if isinstance(source, (str, Path)):
        source_path = Path(source)
        universe_lf = pl.scan_parquet(source)
        if panel_rows_path is None:
            from just_prs.panel_rows import panel_rows_filename

            beside = source_path.with_name(panel_rows_filename(genome_build))
            panel_rows_path = beside if parquet_cache_is_readable(beside) else None
    elif isinstance(source, pl.DataFrame):
        universe_lf = source.lazy()
    elif isinstance(source, pl.LazyFrame):
        universe_lf = source
    else:
        raise TypeError(f"Unsupported reference-universe source: {type(source)!r}")

    universe_lf = universe_lf.select(
        pl.col("chrom").cast(pl.Utf8),
        pl.col("pos").cast(pl.Int64),
        pl.col("ref").cast(pl.Utf8),
        pl.col("ref_source").cast(pl.Utf8),
    )

    scope_lf: pl.LazyFrame | None = None
    if scope is not None:
        scope_lf = (scope.lazy() if isinstance(scope, pl.DataFrame) else scope).pipe(
            _select_chrom_pos
        )

    if source_path is None:
        source_path = _sink_injected_universe(universe_lf)
        universe_lf = pl.scan_parquet(source_path)

    frame = universe_lf.filter(pl.col("ref").is_not_null())
    if scope_lf is not None:
        frame = frame.join(scope_lf, on=["chrom", "pos"], how="semi")

    return ReferenceUniverse(
        frame=frame,
        genome_build=genome_build,
        scoped=scope_lf is not None,
        source_path=source_path,
        scope_frame=scope_lf,
        panel_rows_path=panel_rows_path,
    )


def _sql_literal_path(path: Path) -> str:
    """Single-quote a filesystem path for DuckDB ``read_parquet``."""
    return str(path.resolve()).replace("'", "''")


def _geno_table_name(index: int) -> str:
    return f"geno_{index}"


@dataclass
class PreparedGenotypeTables:
    """One DuckDB connection with genomes materialized as tables.

    The genomes do not change between PGS files. Load them once with
    :func:`prepare_genotype_tables`, then pass this handle into
    ``compute_prs_duckdb`` so only the scoring table is replaced. Close the
    handle (or use it as a context manager) when the worker exits.
    """

    conn: duckdb.DuckDBPyConnection
    tables: dict[str, str]
    modes: dict[str, GenotypeInputMode]
    memory_limit: str
    paths: dict[str, Path] = field(default_factory=dict)
    _closed: bool = field(default=False, repr=False)

    def table_name(self, key: str) -> str:
        try:
            return self.tables[key]
        except KeyError as exc:
            raise ValueError(
                f"Unknown genotype table key {key!r}; have {sorted(self.tables)}"
            ) from exc

    def mode_for(self, key: str) -> GenotypeInputMode:
        return self.modes[key]

    def close(self) -> None:
        if self._closed:
            return
        self.conn.close()
        self._closed = True

    def __enter__(self) -> PreparedGenotypeTables:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def prepare_genotype_tables(
    samples: Mapping[str, Path | str],
    *,
    memory_limit: str | None = None,
    genotype_input_mode: str | GenotypeInputMode = GenotypeInputMode.AUTO,
) -> PreparedGenotypeTables:
    """Materialize each genome parquet as a DuckDB table on one connection.

    Keeps the columns the scoring SQL reads: ``chrom``, ``pos``, ``GT``, ``ref``,
    ``alt``, and ``filter`` when present (AUTO mode still sees gVCF ``RefCall`` /
    ``NON_REF``). Later scores only replace the ``scoring`` relation.
    """
    if not samples:
        raise ValueError("prepare_genotype_tables requires at least one sample")
    mem_limit = memory_limit or _resolve_duckdb_memory_limit()
    conn = duckdb.connect(config={"memory_limit": mem_limit})
    try:
        conn.execute("SET arrow_large_buffer_size = true")
        tables: dict[str, str] = {}
        modes: dict[str, GenotypeInputMode] = {}
        paths: dict[str, Path] = {}
        requested = _normalize_genotype_input_mode(genotype_input_mode)
        for index, (key, raw_path) in enumerate(samples.items()):
            path = Path(raw_path)
            if not path.is_file():
                raise FileNotFoundError(f"Genotype parquet for {key!r} not found: {path}")
            geno_lf = read_genotypes(path)
            modes[key] = (
                _infer_genotype_input_mode(geno_lf)
                if requested == GenotypeInputMode.AUTO
                else requested
            )
            raw_names = set(pl.scan_parquet(path).collect_schema().names())
            if "chrom" not in raw_names:
                raise ValueError(f"Genotype parquet for {key!r} has no chrom column: {path}")
            if "GT" not in raw_names:
                raise ValueError(f"Genotype parquet for {key!r} has no GT column: {path}")
            cols = ["chrom"]
            if "pos" in raw_names:
                cols.append("pos")
            elif "start" in raw_names:
                cols.append("start AS pos")
            else:
                raise ValueError(f"Genotype parquet for {key!r} has no pos/start column: {path}")
            cols.append("GT")
            for extra in ("ref", "alt", "filter"):
                if extra in raw_names:
                    cols.append(extra)
            select_sql = ", ".join(cols)
            table = _geno_table_name(index)
            conn.execute(
                f"CREATE TABLE {table} AS SELECT {select_sql} "
                f"FROM read_parquet('{_sql_literal_path(path)}')"
            )
            tables[key] = table
            paths[key] = path
    except Exception:
        conn.close()
        raise
    log_message(
        message_type="prs:genotype_tables_prepared",
        n_samples=len(tables),
        memory_limit=mem_limit,
        keys=list(tables),
    )
    return PreparedGenotypeTables(
        conn=conn,
        tables=tables,
        modes=modes,
        memory_limit=mem_limit,
        paths=paths,
    )


def _normalize_genotype_columns(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Ensure genotype LazyFrame has the columns expected by compute_prs.

    polars-bio produces ``start`` while compute_prs joins on ``pos``.
    This renames ``start`` → ``pos`` when the caller passes an external
    LazyFrame that hasn't been through ``read_genotypes()``.
    """
    cols = lf.collect_schema().names()
    if "pos" not in cols and "start" in cols:
        lf = lf.rename({"start": "pos"})
    return lf


def _resolve_scoring(
    scoring_file: Path | pl.LazyFrame | str,
    genome_build: str,
    cache_dir: Path,
) -> pl.LazyFrame:
    """Resolve a scoring file argument into a LazyFrame.

    Accepts a Path to a local file, a PGS ID string, or an existing LazyFrame.
    """
    if isinstance(scoring_file, pl.LazyFrame):
        return scoring_file
    if isinstance(scoring_file, Path):
        return parse_scoring_file(scoring_file)
    if isinstance(scoring_file, str) and scoring_file.upper().startswith("PGS"):
        return load_scoring(scoring_file, cache_dir=cache_dir, genome_build=genome_build)
    return parse_scoring_file(Path(scoring_file))


class ScoringModelFlag(enum.StrEnum):
    """Scoring-file features the additive engines do not model."""

    DOMINANT = "dominant"
    RECESSIVE = "recessive"
    INTERACTION = "interaction"
    DIPLOTYPE = "diplotype"
    HAPLOTYPE = "haplotype"
    RATIO_WEIGHTS = "ratio_weights"
    DOSAGE_WEIGHTS_IGNORED = "dosage_weights_ignored"


_FLAG_COLUMNS: dict[str, ScoringModelFlag] = {
    "is_dominant": ScoringModelFlag.DOMINANT,
    "is_recessive": ScoringModelFlag.RECESSIVE,
    "is_interaction": ScoringModelFlag.INTERACTION,
    "is_diplotype": ScoringModelFlag.DIPLOTYPE,
    "is_haplotype": ScoringModelFlag.HAPLOTYPE,
}


def _is_ratio_weight_type(weight_type: str | None) -> bool:
    """``Odds Ratio`` / ``Hazard Ratio`` weights, as opposed to their logs or betas."""
    if not weight_type:
        return False
    text = weight_type.strip().lower()
    if "log" in text or "beta" in text:
        return False
    return text in {"or", "hr", "rr"} or "odds ratio" in text or "hazard ratio" in text


def scoring_model_flags(
    scoring_lf: pl.LazyFrame,
    header: dict[str, str] | None = None,
) -> list[ScoringModelFlag]:
    """Flag a scoring model that ``sum(effect_weight * dosage)`` only approximates.

    The PGS Catalog marks dominant, recessive, interaction, diplotype and
    haplotype rows with typed ``is_*`` columns, and ratio-scale weights (PGS000152
    to 162: "Odds Ratio over expected risk") in the ``weight_type`` header. A file
    with both ``effect_weight`` and ``dosage_*_weight`` (PGS002246/7/53) is scored
    from ``effect_weight``. Haplotype and non-nucleotide effect alleles score 0.
    These scores are still computed additively; the flags say so instead of
    staying silent.
    """
    columns = scoring_lf.collect_schema().names()
    present = [c for c in _FLAG_COLUMNS if c in columns]
    flags: list[ScoringModelFlag] = []
    if present:
        truthy = scoring_lf.select(
            pl.col(c).cast(pl.Utf8).str.to_lowercase().is_in(["true", "1"]).any().alias(c)
            for c in present
        ).collect()
        flags.extend(_FLAG_COLUMNS[c] for c in present if bool(truthy[c][0]))
    if header is not None and _is_ratio_weight_type(header.get("weight_type")):
        flags.append(ScoringModelFlag.RATIO_WEIGHTS)
    if "effect_weight" in columns and all(c in columns for c in DOSAGE_WEIGHT_COLUMNS):
        flags.append(ScoringModelFlag.DOSAGE_WEIGHTS_IGNORED)
    return flags


def _scoring_header(
    scoring_file: Path | pl.LazyFrame | str,
    genome_build: str,
    cache_dir: Path,
) -> dict[str, str] | None:
    """The PGS header of a scoring file given by path or PGS ID (None for a frame)."""
    if isinstance(scoring_file, pl.LazyFrame):
        return None
    if isinstance(scoring_file, str) and scoring_file.upper().startswith("PGS"):
        path = ensure_scoring_file(scoring_file, cache_dir=cache_dir, genome_build=genome_build, mirror=True)
    else:
        path = Path(scoring_file)
    return read_scoring_header(path)


class FormulaStatus(enum.StrEnum):
    """Whether the engines compute a scoring file's formula as the file defines it (#23)."""

    #: ``sum(effect_weight * dosage)``, or per-dosage weights, is the file's own formula.
    EXACT = "exact"
    #: The file defines another formula; the score is the additive sum, an approximation.
    APPROXIMATED = "approximated"


#: Flags whose formula no engine implements: a score carrying one is approximated.
#: Dominant and recessive rows are modelled as PLINK2 ``--score`` models them
#: (#23 part 2), so they are not in the set; a row marked both is.
APPROXIMATED_FLAGS: frozenset[ScoringModelFlag] = frozenset(ScoringModelFlag) - {
    ScoringModelFlag.DOMINANT,
    ScoringModelFlag.RECESSIVE,
}

#: ``_formula`` codes per scoring row (``_normalize_scoring_columns``).
FORMULA_ADDITIVE = 0
#: ``min(dose, 1)``: one or two copies of the effect allele count as one.
FORMULA_DOMINANT = 1
#: ``max(dose - 1, 0)``: only two copies count, as one.
FORMULA_RECESSIVE = 2


def _flag_true(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Utf8).str.to_lowercase().is_in(["true", "1"]).fill_null(False)


def _formula_expr(columns: list[str]) -> pl.Expr:
    """``_formula`` of each row: dominant or recessive when exactly one of the two is marked.

    PLINK2 ``--score`` models a dominant row as ``min(dose, 1)`` and a recessive one
    as ``max(dose - 1, 0)`` on diploid genotypes. A row marked both is undefined and
    stays additive (``scoring_formula`` counts it as unsupported), as does a row also
    marked interaction, haplotype or diplotype (PGS004700's recessive HLA haplotypes:
    the dose of a haplotype is not a SNV dose); a per-dosage-weight file has no single
    dose to transform.
    """
    if is_dosage_weight_format(columns) or not ({"is_dominant", "is_recessive"} & set(columns)):
        return pl.lit(FORMULA_ADDITIVE, dtype=pl.Int8).alias("_formula")
    dominant = _flag_true("is_dominant") if "is_dominant" in columns else pl.lit(False)
    recessive = _flag_true("is_recessive") if "is_recessive" in columns else pl.lit(False)
    other_model = [_flag_true(c) for c in ("is_interaction", "is_haplotype", "is_diplotype") if c in columns]
    plain = pl.any_horizontal(other_model).not_() if other_model else pl.lit(True)
    return (
        pl.when(plain & dominant & recessive.not_()).then(pl.lit(FORMULA_DOMINANT))
        .when(plain & recessive & dominant.not_()).then(pl.lit(FORMULA_RECESSIVE))
        .otherwise(pl.lit(FORMULA_ADDITIVE))
        .cast(pl.Int8)
        .alias("_formula")
    )


class ScoringFormula(BaseModel):
    """A scoring file's formula family, read from the file alone (#23)."""

    flags: list[str] = Field(default_factory=list)
    status: FormulaStatus = FormulaStatus.EXACT
    #: Rows whose formula the engines do not implement: rows marked by a flagged
    #: ``is_*`` column, or every row when the flag is the whole file's (ratio
    #: weights, ignored per-dosage weights).
    unsupported_terms: int = 0
    #: Rows the engines model as dominant or recessive (PLINK2 ``--score``), not additively.
    modelled_terms: int = 0


def scoring_formula(
    scoring_lf: pl.LazyFrame,
    header: dict[str, str] | None = None,
) -> ScoringFormula:
    """The formula family of a scoring file: its flags, status and unsupported row count."""
    flags = scoring_model_flags(scoring_lf, header)
    names = scoring_lf.collect_schema().names()
    flag_names = [str(f) for f in flags]
    unsupported = [f for f in flags if f in APPROXIMATED_FLAGS]
    modelled_expr = _formula_expr(names) != FORMULA_ADDITIVE
    file_wide = {ScoringModelFlag.RATIO_WEIGHTS, ScoringModelFlag.DOSAGE_WEIGHTS_IGNORED}
    if any(f in file_wide for f in unsupported):
        counts = scoring_lf.select(pl.len().alias("n"), modelled_expr.cast(pl.Int64).sum().alias("m")).collect()
        count, modelled = int(counts["n"][0]), int(counts["m"][0] or 0)
        return ScoringFormula(
            flags=flag_names, status=FormulaStatus.APPROXIMATED, unsupported_terms=count, modelled_terms=modelled,
        )
    marked: list[pl.Expr] = [_flag_true(c) for c, f in _FLAG_COLUMNS.items() if f in unsupported]
    if "is_dominant" in names and "is_recessive" in names and not is_dosage_weight_format(names):
        # Marked both: no defined formula, scored additively.
        marked.append(_flag_true("is_dominant") & _flag_true("is_recessive"))
    elif is_dosage_weight_format(names):
        # Per-dosage weights carry their own genotype model; a dominant or recessive
        # mark on top of them is not applied.
        marked.extend(_flag_true(c) for c in ("is_dominant", "is_recessive") if c in names)
    unsupported_expr = pl.any_horizontal(marked) if marked else pl.lit(False)
    counts = scoring_lf.select(
        unsupported_expr.cast(pl.Int64).sum().alias("u"), modelled_expr.cast(pl.Int64).sum().alias("m"),
    ).collect()
    count, modelled = int(counts["u"][0] or 0), int(counts["m"][0] or 0)
    if count == 0:
        return ScoringFormula(flags=flag_names, modelled_terms=modelled)
    return ScoringFormula(
        flags=flag_names, status=FormulaStatus.APPROXIMATED, unsupported_terms=count, modelled_terms=modelled,
    )


def _scoring_formula(
    scoring_file: Path | pl.LazyFrame | str,
    scoring_lf: pl.LazyFrame,
    genome_build: str,
    cache_dir: Path,
    pgs_id: str,
) -> ScoringFormula:
    formula = scoring_formula(scoring_lf, _scoring_header(scoring_file, genome_build, cache_dir))
    if formula.status == FormulaStatus.APPROXIMATED:
        log_message(
            message_type="prs:scored_additively_despite_model_flags", pgs_id=pgs_id,
            flags=formula.flags, unsupported_terms=formula.unsupported_terms,
        )
    return formula


DOSAGE_WEIGHT_COLUMNS = ("dosage_0_weight", "dosage_1_weight", "dosage_2_weight")


def is_dosage_weight_format(columns: list[str]) -> bool:
    """Check if a scoring file uses per-dosage-level weights (GenoBoost format)."""
    return all(c in columns for c in DOSAGE_WEIGHT_COLUMNS) and "effect_weight" not in columns


def _normalize_scoring_columns(scoring_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Normalize scoring file columns to use harmonized position columns when available.

    Harmonized files from PGS Catalog have hm_chr and hm_pos columns that should
    be preferred over the original chr_name and chr_position.

    Supports two weight formats:
    - Standard additive: ``effect_weight`` column
    - Per-dosage (GenoBoost): ``dosage_0_weight``, ``dosage_1_weight``,
      ``dosage_2_weight`` columns (non-linear scoring model)
    """
    columns = scoring_lf.collect_schema().names()

    rename_exprs: list[pl.Expr] = []

    if "hm_chr" in columns and "hm_pos" in columns:
        rename_exprs.append(
            pl.col("hm_chr").cast(pl.Utf8).str.replace("(?i)^chr", "").alias("chr_name_norm")
        )
        rename_exprs.append(pl.col("hm_pos").cast(pl.Int64).alias("chr_pos_norm"))
    elif "chr_name" in columns and "chr_position" in columns:
        rename_exprs.append(
            pl.col("chr_name").cast(pl.Utf8).str.replace("(?i)^chr", "").alias("chr_name_norm")
        )
        rename_exprs.append(pl.col("chr_position").cast(pl.Int64).alias("chr_pos_norm"))
    else:
        raise ValueError(
            f"Scoring file must have (hm_chr, hm_pos) or (chr_name, chr_position). "
            f"Found columns: {columns}"
        )

    if "effect_allele" not in columns:
        raise ValueError(f"Scoring file must have 'effect_allele' column. Found: {columns}")

    dosage_weight = is_dosage_weight_format(columns)

    if dosage_weight:
        for col in DOSAGE_WEIGHT_COLUMNS:
            rename_exprs.append(pl.col(col).cast(pl.Float64))
    elif "effect_weight" in columns:
        rename_exprs.append(pl.col("effect_weight").cast(pl.Float64))
    else:
        raise ValueError(
            f"Scoring file must have 'effect_weight' or dosage weight columns "
            f"(dosage_0_weight, dosage_1_weight, dosage_2_weight). Found: {columns}"
        )

    rename_exprs.append(pl.col("effect_allele").cast(pl.Utf8))

    if "other_allele" in columns:
        rename_exprs.append(pl.col("other_allele").cast(pl.Utf8))
    rename_exprs.extend(_other_allele_exprs(columns))
    # Whether the file has the column at all: the curve reads an empty cell and a missing column
    # differently (``panel_rows``), and a later step may add an empty one.
    rename_exprs.append(pl.lit("other_allele" in columns).alias("_has_other"))

    if "reference_allele" in columns:
        rename_exprs.append(pl.col("reference_allele").cast(pl.Utf8))
    else:
        rename_exprs.append(pl.lit(None, dtype=pl.Utf8).alias("reference_allele"))

    if "allelefrequency_effect" in columns:
        rename_exprs.append(
            pl.col("allelefrequency_effect").cast(pl.Float64, strict=False)
        )
    rename_exprs.append(_formula_expr(columns))

    return scoring_lf.select(rename_exprs).with_row_index("_srow")


def _other_allele_exprs(columns: list[str]) -> list[pl.Expr]:
    """``other_candidates`` and ``effect_is_snv``: the row side of the allele-aware join.

    ``other_candidates`` is the author's ``other_allele`` when given, else the PGS
    Catalog's ``/``-separated ``hm_inferOtherAllele`` candidates. It stays a
    string; only the few rows that need the full check split it
    (``vcf.other_alleles_expr``). ``effect_is_snv`` marks a row whose effect
    allele and every candidate are single bases. ``_srow`` (added by the caller)
    identifies the scoring row, so a position holding several records still
    scores each row once. See ``vcf.allele_compatible_expr``.
    """
    effect = pl.col("effect_allele").cast(pl.Utf8)
    candidates: pl.Expr = pl.lit(None, dtype=pl.Utf8)
    for col in ("hm_inferOtherAllele", "other_allele"):
        if col in columns:
            value = pl.col(col).cast(pl.Utf8)
            candidates = pl.when(value.str.len_chars() > 0).then(value).otherwise(candidates)
    effect_is_snv = (
        (effect.str.len_chars() == 1)
        & (candidates.is_null() | candidates.str.contains(r"^[^/]?(/[^/]?)*$"))
    ).fill_null(False)
    return [candidates.alias("other_candidates"), effect_is_snv.alias("effect_is_snv")]


def _normalize_genotype_input_mode(mode: str | GenotypeInputMode) -> GenotypeInputMode:
    """Validate and normalize genotype input mode values."""
    if isinstance(mode, GenotypeInputMode):
        return mode
    try:
        return GenotypeInputMode(str(mode))
    except ValueError as exc:
        valid = ", ".join(m.value for m in GenotypeInputMode)
        raise ValueError(f"Unknown genotype_input_mode {mode!r}; expected one of: {valid}") from exc


def _infer_genotype_input_mode(genotypes_lf: pl.LazyFrame) -> GenotypeInputMode:
    """Best-effort mode detection from normalized genotype rows.

    Facet evidence takes precedence. Use symbolic alleles and RefCall only
    as a fallback for legacy parquets and externally supplied frames.
    """
    cols = genotypes_lf.collect_schema().names()
    if BLOCKS_MARKER in cols:
        return GenotypeInputMode.ALL_SITES
    if VARIANT_ONLY_MARKER in cols:
        return GenotypeInputMode.VARIANT_ONLY
    sample_exprs: list[pl.Expr] = []
    if "alt" in cols:
        sample_exprs.append(pl.col("alt").cast(pl.Utf8).str.contains_any(["NON_REF", "<*>"]).any().alias("has_non_ref"))
    if "filter" in cols:
        sample_exprs.append(pl.col("filter").cast(pl.Utf8).str.contains("RefCall", literal=True).any().alias("has_refcall"))
    if not sample_exprs:
        return GenotypeInputMode.VARIANT_ONLY
    sample = genotypes_lf.select(sample_exprs).limit(1).collect()
    if any(bool(sample[col][0]) for col in sample.columns):
        return GenotypeInputMode.ALL_SITES
    return GenotypeInputMode.VARIANT_ONLY


def _resolve_genotype_input_mode(
    mode: str | GenotypeInputMode,
    genotypes_lf: pl.LazyFrame,
) -> GenotypeInputMode:
    """Resolve ``auto`` into an executable genotype input mode."""
    normalized = _normalize_genotype_input_mode(mode)
    if normalized == GenotypeInputMode.AUTO:
        return _infer_genotype_input_mode(genotypes_lf)
    return normalized


def _add_ploidy_columns(
    scoring_norm: pl.LazyFrame,
    karyotype: KaryotypeCall,
    genome_build: str,
    x_coding: XChromosomeCoding | str,
) -> pl.LazyFrame:
    """``_ploidy`` (copies of the row's region) and ``_dose_scale`` per scoring row.

    ``_dose_scale`` is 2 on a one-copy non-PAR X row under ``dosage_compensation``,
    else 1. That is PLINK2's ``--xchr-model 2``: it doubles a man's X and nothing
    else, and counts Y and MT once under every model (measured on PLINK2 a6.33).
    """
    compensate = XChromosomeCoding(x_coding) == XChromosomeCoding.DOSAGE_COMPENSATION
    return scoring_norm.with_columns(
        ploidy_expr(karyotype.karyotype, genome_build).alias("_ploidy"),
    ).with_columns(
        pl.when(pl.lit(compensate) & (pl.col("_ploidy") == 1) & (pl.col("chr_name_norm").cast(pl.Utf8) == "X"))
        .then(pl.lit(2))
        .otherwise(pl.lit(1))
        .cast(pl.Int8)
        .alias("_dose_scale"),
    )


def _karyotype_result_fields(
    karyotype: KaryotypeCall,
    x_coding: XChromosomeCoding | str,
    variants_hemizygous: int,
    variants_counted_once: int,
) -> dict[str, object]:
    """``variants_counted_once``: scored one-copy rows not doubled by ``_dose_scale``.

    The legacy 1000G curves (``{panel}_distributions.parquet``) count every such
    row twice, so any of them makes the result differ from those curves.
    """
    coding = XChromosomeCoding(x_coding)
    return {
        "karyotype": karyotype.karyotype.value,
        "karyotype_source": karyotype.source.value,
        "x_coding": coding.value,
        "variants_hemizygous": variants_hemizygous,
        "reference_coding_mismatch": variants_counted_once > 0,
    }


def _formula_one_copy_expr() -> pl.Expr:
    """A dominant or recessive row outside the diploid genome: never scored (#23)."""
    return (pl.col("_formula") != FORMULA_ADDITIVE) & (pl.col("_ploidy") != 2)


def _reference_usable_expr() -> pl.Expr:
    """An absent row's known REF, usable for a hom-ref dose (not on a one-copy formula row)."""
    return (
        pl.col("reference_allele").is_not_null()
        & (pl.col("reference_allele").str.len_chars() > 0)
        & _formula_one_copy_expr().not_()
    )


def _formula_dose_expr(has_frequency: bool, column: str = "resolved_dosage") -> pl.Expr:
    """A dose (``column``) under the row's formula: PLINK2 ``--score``'s dominant / recessive.

    Diploid rows only (a one-copy formula row is null). A frequency-filled row takes
    the formula's expected dose under Hardy–Weinberg: ``1 - (1 - f)^2`` dominant,
    ``f^2`` recessive. ``min``/``max`` keep a null dose null.
    """
    dose = pl.col(column).cast(pl.Float64)
    formula = pl.col("_formula")
    chain = pl.when(formula == FORMULA_ADDITIVE).then(dose).when(pl.col("_ploidy") != 2).then(
        pl.lit(None, dtype=pl.Float64)
    )
    if has_frequency:
        freq = pl.col("allelefrequency_effect")
        chain = (
            chain.when(pl.col("is_maf_filled") & (formula == FORMULA_DOMINANT)).then(1.0 - (1.0 - freq).pow(2))
            .when(pl.col("is_maf_filled")).then(freq.pow(2))
        )
    return (
        chain.when(formula == FORMULA_DOMINANT).then(dose.clip(upper_bound=1.0))
        .otherwise((dose - 1.0).clip(lower_bound=0.0))
        .alias(column)
    )


def _gt_no_call_expr(gt_col: str = "GT") -> pl.Expr:
    """Return an expression identifying missing/no-call genotypes (haploid calls are called)."""
    return gt_no_call_expr(gt_col)


def _panel_copies_polars(pairs: pl.DataFrame) -> pl.DataFrame:
    """``_srow, panel_copies``: the polars twin of :func:`_record_events_sql`, summed per row."""
    has_other = "other_allele" in pairs.columns
    known = pairs.filter(pl.col("_panel_ref").is_not_null() & pl.col("_gt_raw").is_not_null()).select(
        "_srow", "ref", "alt", "effect_allele", "_ploidy", "_panel_ref", "_panel_snv",
        (pl.when("_has_other").then("other_allele") if has_other else pl.lit(None, dtype=pl.Utf8)).alias("_named_other"),
        *(index.alias(name) for index, name in zip(gt_allele_indices("_gt_raw"), ("_i1", "_i2"), strict=True)),
    )

    def copies(row: dict[str, object]) -> int | None:
        ref, alt, panel_ref = str(row["ref"]), str(row["alt"] or ""), str(row["_panel_ref"])
        if ref == alt or not (ref.startswith(panel_ref) or panel_ref.startswith(ref)):
            return None
        effect, other = str(row["effect_allele"]), row["_named_other"] or None
        counted_alt = other if effect == panel_ref else effect
        target = _event(panel_ref, str(counted_alt)) if counted_alt else None
        alts = alt.replace(",", "|").split("|")

        def counts(index: int | None) -> int:
            if not index or index > len(alts):
                return 0
            one = alts[index - 1]
            event = _event(ref, one)
            if target is not None:
                return int(event == target)
            is_snv = len(event[0]) == len(event[1]) == 1
            return int(not set(one) & set("<*.") and event[0] == panel_ref and is_snv == row["_panel_snv"])

        return counts(row["_i1"]) + (counts(row["_i2"]) if row["_ploidy"] == 2 else 0)

    # Most rows: one-base alleles throughout, told by plain comparisons.
    plain = biallelic_snv_record_expr() & (pl.col("_panel_ref").str.len_chars() == 1) & (pl.col("ref") != pl.col("alt"))
    named = pl.when(pl.col("effect_allele") == pl.col("_panel_ref")).then("_named_other").otherwise("effect_allele")
    hit = (
        pl.when(named.is_null() | (named == "")).then(pl.col("_panel_snv") & ~pl.col("alt").is_in([".", "*"]))
        .otherwise(named == pl.col("alt"))
    )
    simple = known.filter(plain).select(
        "_srow",
        pl.when(pl.col("ref") == pl.col("_panel_ref")).then(
            (hit & (pl.col("_i1") == 1)).fill_null(False).cast(pl.Int64)
            + (hit & (pl.col("_i2") == 1) & (pl.col("_ploidy") == 2)).fill_null(False).cast(pl.Int64)
        ).alias("_n"),
    )
    rest = known.filter(~plain)
    counted = pl.Series("_n", [copies(row) for row in rest.iter_rows(named=True)], dtype=pl.Int64)
    return (
        pl.concat([simple, rest.select("_srow").with_columns(counted)])
        .group_by("_srow")
        .agg(pl.when(pl.col("_n").null_count() == 0).then(pl.col("_n").sum()).alias("panel_copies"))
    )


def _match_genotypes_polars(
    scoring_norm: pl.LazyFrame,
    genotypes_lf: pl.LazyFrame,
    resolved_mode: GenotypeInputMode,
) -> pl.LazyFrame:
    """One row per scoring row, carrying the genotype record that is its variant.

    The join is on ``(chrom, pos)``, then ``allele_compatible_expr`` decides
    whether each record is this row's variant and ``dosage`` counts the effect
    allele in its GT; when several records share the
    position the compatible one wins, so a row is never scored twice. A row whose
    position has only incompatible records keeps the record's ``ref``/``alt`` for
    inspection, gets ``GT = null`` and ``is_allele_mismatch = True``, and is then
    scored as an absent locus. Outside variant-only mode, rows with no record at
    all are dropped (an absent locus is unavailable there), as the old inner join did.
    Mirrors ``_duckdb_matched_sql``.
    """
    genotypes = genotypes_lf.select(
        pl.col("chrom").cast(pl.Utf8),
        pl.col("pos").cast(pl.Int64),
        pl.col("ref").cast(pl.Utf8),
        pl.col("alt").cast(pl.Utf8),
        pl.col("GT").cast(pl.Utf8).alias("_gt_raw"),
    )
    # Materialized once: it is scoring-file sized, and every step below reads
    # it twice (the decided/undecided split, then the repeated-row split).
    pairs = scoring_norm.join(
        genotypes,
        left_on=["chr_name_norm", "chr_pos_norm"],
        right_on=["chrom", "pos"],
        how="left",
    ).collect()
    copies = _panel_copies_polars(pairs)
    # List operations are the expensive part. A biallelic one-base record
    # against an SNV row (most rows) is decided, and dosed, by plain string
    # comparisons; only indels, multi-allelic records and indel rows split lists.
    absent = pl.col("_gt_raw").is_null()
    decided = pl.col("effect_is_snv") & biallelic_snv_record_expr()
    pairs = pl.concat([
        pairs.filter(absent).with_columns(
            pl.lit(False).alias("_allele_ok"),
            pl.lit(0, dtype=pl.Int64).alias("dosage"),
        ),
        pairs.filter(~absent & decided).with_columns(
            pl.lit(True).alias("_allele_ok"),
            biallelic_dosage_expr(gt_col="_gt_raw"),
        ),
        pairs.filter(~absent & ~decided).with_columns(
            allele_compatible_expr().alias("_allele_ok"),
            compute_dosage_expr(gt_col="_gt_raw"),
        ),
    ])
    # A scoring row joins several records only where the input repeats a
    # position; only those rows are ranked (compatible record first) and cut to one.
    pairs = pairs.with_columns(pl.col("_srow").is_duplicated().alias("_repeated"))
    repeated = pl.col("_repeated")
    pairs = pairs.join(copies, on="_srow", how="left")
    picked = pl.concat([
        pairs.filter(~repeated),
        pairs.filter(repeated)
        .sort(
            ["_srow", "_allele_ok", "ref", "alt"],
            descending=[False, True, False, False],
            nulls_last=True,
        )
        .unique(subset=["_srow"], keep="first", maintain_order=True),
    ]).drop("_repeated")
    # Outside diploid regions (a man's non-PAR X/Y, MT, a woman's Y) the GT is
    # read against the karyotype: a diploid-written hom counts once, a het or
    # any call where there is no copy is a ploidy conflict, scored as a no-call.
    first, second = gt_allele_indices("_gt_raw")
    diploid_written = second.is_not_null()
    # A dominant or recessive row has no formula for one copy (PLINK2 refuses them
    # off the diploid genome): its call there is a no-call too (#23).
    conflict = (
        pl.col("_allele_ok")
        & first.is_not_null()
        & (
            (pl.col("_ploidy") == 0)
            | ((pl.col("_ploidy") == 1) & diploid_written & (first != second))
            | (pl.col("_formula") != FORMULA_ADDITIVE)
        )
    ).fill_null(False)
    diploid_region = pl.col("_ploidy") == 2
    picked = pl.concat([
        picked.filter(diploid_region).with_columns(pl.lit(False).alias("is_ploidy_conflict")),
        picked.filter(~diploid_region).with_columns(
            conflict.alias("is_ploidy_conflict"),
            pl.when(conflict).then(pl.lit(0, dtype=pl.Int64))
            .when((pl.col("_ploidy") == 1) & diploid_written).then(pl.col("dosage") // 2)
            .otherwise(pl.col("dosage"))
            .alias("dosage"),
        ),
    ]).lazy()
    if resolved_mode != GenotypeInputMode.VARIANT_ONLY:
        picked = picked.filter(pl.col("_gt_raw").is_not_null())
    return picked.with_columns(
        pl.when(pl.col("_allele_ok")).then(pl.col("_gt_raw")).otherwise(None).alias("GT"),
        (pl.col("_gt_raw").is_not_null() & pl.col("_allele_ok").not_()).alias("is_allele_mismatch"),
    ).drop("_gt_raw", "_allele_ok")


def _norm_cdf(x: float) -> float:
    """Standard normal CDF using math.erfc (no scipy dependency)."""
    return 0.5 * math.erfc(-x / math.sqrt(2))


_VCF_SUFFIXES = (".vcf", ".vcf.gz", ".vcf.bgz")


def _detect_build_mismatch(
    vcf_path: Path | str, genome_build: str
) -> tuple[str | None, bool]:
    """Best-effort: detect the VCF's own genome build and flag a build mismatch (F4).

    Only attempts detection on a real, VCF-suffixed, existing file. Returns
    ``(None, False)`` for pre-normalized genotype inputs (parquet/array/empty path)
    where no VCF header is available — never guesses a mismatch it can't prove.
    """
    text = str(vcf_path)
    if not text or not text.endswith(_VCF_SUFFIXES):
        return None, False
    path = Path(vcf_path)
    if not path.exists():
        return None, False
    try:
        detected = detect_genome_build(path)
    except (OSError, ValueError):
        return None, False
    if detected is None:
        return None, False
    mismatch = detected != genome_build
    if mismatch:
        log_message(
            message_type="prs:build_mismatch",
            pgs_vcf_build=detected,
            scoring_build=genome_build,
            vcf_path=text,
        )
    return detected, mismatch


def _normalize_restoration_scope(
    scope: RestorationScope | None,
    cache_dir: Path,
    genome_build: str,
) -> bool | pl.LazyFrame:
    """Resolve a user-facing scope into ``True`` (whole universe), ``False`` (off),
    or a ``(chrom, pos)`` LazyFrame (restricted set).

    - ``False``/``None`` -> ``False`` (no restoration).
    - ``True`` -> ``True`` (the universe itself is the eligible set; no duplication).
    - ``Chip`` -> the chip's typed positions for ``genome_build`` (GSA ships both
      A2/GRCh38 and A1/GRCh37 manifests); if the chip has no manifest for that build
      it degrades to ``False`` + a log, never silently mis-fills.
    - ``Path`` / ``pl.DataFrame`` -> a custom set (accepts ``chrom`` or ``chr_norm``).
    """
    if scope is False or scope is None:
        return False
    if scope is True:
        return True
    if isinstance(scope, Chip):
        try:
            positions = chip_typed_positions(scope, cache_dir, build=genome_build)
        except (NotImplementedError, ValueError) as exc:
            log_message(
                message_type="prs:restoration_scope_unavailable",
                chip=str(scope),
                genome_build=genome_build,
                reason=str(exc),
            )
            return False
        return positions.lazy().pipe(_select_chrom_pos)
    if isinstance(scope, pl.DataFrame):
        return scope.lazy().pipe(_select_chrom_pos)
    if isinstance(scope, (str, Path)):
        return pl.scan_parquet(scope).pipe(_select_chrom_pos)
    raise ValueError(f"Unsupported restoration scope: {scope!r}")


def _select_chrom_pos(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Normalize a position-set frame to unique ``(chrom, pos)`` (accepts chr_norm)."""
    cols = lf.collect_schema().names()
    chrom_col = "chrom" if "chrom" in cols else ("chr_norm" if "chr_norm" in cols else None)
    if chrom_col is None or "pos" not in cols:
        raise ValueError(f"Position set must have (chrom|chr_norm, pos); got {cols}")
    return lf.select(
        pl.col(chrom_col).cast(pl.Utf8).str.replace("(?i)^chr", "").alias("chrom"),
        pl.col("pos").cast(pl.Int64),
    ).unique()


# A strict score keeps its theoretical statistics only at full weight-mass coverage.
# The matched and total masses are two float sums over the same rows (DuckDB's
# parallel SUM can differ from polars' in the last digit), so "full" tolerates that.
_FULL_COVERAGE_TOLERANCE = 1e-9


def check_scoring_contract(
    scoring_contract: ScoringContract | str,
    *,
    maf_fill: bool = False,
    reference_restoration: RestorationScope | None = False,
    ld_proxy: bool = False,
) -> ScoringContract:
    """Validate the arguments a scoring call combines with its contract.

    Under ``STRICT`` nothing may stand in for a genotype the sample did not report:
    no frequency fill, no LD proxy, and callability only from a caller-supplied
    position set (a ``Path`` or ``pl.DataFrame``). A whole-genome (``True``) or chip
    declaration raises: it says where a caller *could* have called, not that this
    sample's call at the position was made. Entry points call this first, so a batch
    refuses before it fetches or scores anything.
    """
    try:
        contract = ScoringContract(scoring_contract)
    except ValueError as exc:
        valid = ", ".join(c.value for c in ScoringContract)
        raise ValueError(f"Unknown scoring_contract {scoring_contract!r}; expected one of: {valid}") from exc
    if contract is ScoringContract.DEFAULT:
        return contract
    if maf_fill:
        raise ValueError(
            "The strict scoring contract never fills a missing genotype from a training "
            "frequency: pass maf_fill=False."
        )
    if ld_proxy:
        raise ValueError(
            "The strict scoring contract scores reported genotypes only, never an LD proxy: "
            "pass ld_proxy=False."
        )
    # Chip is a StrEnum: test it before any str/Path check.
    if isinstance(reference_restoration, Chip):
        raise ValueError(
            f"The strict scoring contract does not take a chip ({reference_restoration}) as "
            "evidence of callability: a chip manifest lists the positions an array types, not "
            "a call this sample made. Pass a (chrom, pos) set of positions proven callable "
            "(a Path or pl.DataFrame), or False."
        )
    if reference_restoration is True:
        raise ValueError(
            "The strict scoring contract does not read reference_restoration=True (the whole "
            "genome) as evidence of callability: a variant-only file does not say which absent "
            "positions were callable. Pass a (chrom, pos) set of positions proven callable "
            "(a Path or pl.DataFrame), or False."
        )
    return contract


def strict_coverage_is_full(weight_mass_coverage: float | None) -> bool:
    """Whether a strict score covers its whole weight mass (``None``: no mass, not full)."""
    return weight_mass_coverage is not None and weight_mass_coverage >= 1.0 - _FULL_COVERAGE_TOLERANCE


MATCHED_TERMS_PERCENTILE_METHOD = "theoretical_matched_terms"
"""``percentile_method`` of a strict score placed on a theoretical distribution
recomputed over exactly its matched terms (just-dna-format D14: a reference the
consumer recomputes over the matched terms, labelled with its basis and coverage)."""

MATCHED_TERMS_BASIS = "matched_terms"
"""``PRSResult.theoretical_basis`` of statistics summed over the matched terms only."""


@dataclass
class _MatchedTermSums:
    """Additive sums of the matched-terms theoretical statistics (both contracts; A4, B4).

    A matched term is a row that contributed a dose: an observed call, an assumed
    hom-ref or restored locus (default), a callable reference (strict), or a
    frequency-filled locus (``maf_fill``). Its expected dose is
    ``_dose_scale * _ploidy * f`` and its variance ``_dose_scale^2 * _ploidy * f * (1 - f)``
    (Hardy–Weinberg, independent loci), so a man's non-PAR X, Y and MT terms count the
    copies the score counts. A dominant or recessive term (#23, diploid only) is a
    Bernoulli dose with P = 1 - (1 - f)^2 or f^2: mean ``w * P``, variance
    ``w^2 * P * (1 - P)``. A frequency-filled row adds its expected dose and no
    variance: its dose is that constant in every person. ``shared_sites`` counts
    genotyped matched rows per site that the scoring file lists more than once: two
    counted alleles at one site have dependent dosages.
    """

    mean: float = 0.0
    variance: float = 0.0
    n_with_frequency: int = 0
    n_missing_frequency: int = 0
    shared_sites: dict[str, int] = field(default_factory=dict)

    def add(self, other: _MatchedTermSums) -> None:
        self.mean += other.mean
        self.variance += other.variance
        self.n_with_frequency += other.n_with_frequency
        self.n_missing_frequency += other.n_missing_frequency
        for site, count in other.shared_sites.items():
            self.shared_sites[site] = self.shared_sites.get(site, 0) + count


def _matched_terms_statistics(
    sums: _MatchedTermSums | None, *, pgs_id: str, dosage_weight: bool, has_frequency_column: bool,
    approximated_strict: bool = False,
) -> tuple[float, float] | None:
    """Mean and SD over the matched terms, or None (logged) when they would not be exact.

    Withheld rather than approximated: per-dosage weights (no single beta), a file
    without frequencies, no matched term, a matched non-zero-weight term without a
    frequency in [0, 1] (the sum and its reference would cover different terms), and
    two matched terms at one site (dependent dosages; the compiler withholds its
    analytic reference there too, just-dna-compiler ``docs/CONSUMING.md``), and under
    strict a file whose formula the engines only approximate (#23).
    """
    reason: str | None = None
    if approximated_strict:
        # Strict scores a model as the file defines it or claims no scale for it (#23):
        # an approximated formula's additive sum has no distribution of the original score.
        reason = "formula_approximated"
    elif dosage_weight:
        reason = "per_dosage_weights"
    elif not has_frequency_column or sums is None:
        reason = "no_allele_frequencies"
    elif sums.n_missing_frequency > 0:
        reason = "matched_term_without_frequency"
    elif any(count > 1 for count in sums.shared_sites.values()):
        reason = "matched_terms_share_a_site"
    elif sums.n_with_frequency == 0:
        reason = "no_matched_terms"
    if reason is not None:
        log_message(
            message_type="prs:matched_terms_statistics_withheld",
            pgs_id=pgs_id,
            reason=reason,
            n_missing_frequency=None if sums is None else sums.n_missing_frequency,
        )
        return None
    assert sums is not None
    return sums.mean, math.sqrt(sums.variance) if sums.variance > 0 else 0.0


def _polars_matched_term_predicates() -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """(matched, frequency usable, genotyped) over the polars engine's resolved rows."""
    weight = pl.col("effect_weight")
    freq = pl.col("allelefrequency_effect")
    matched = pl.col("resolved_dosage").is_not_null() & weight.is_not_null() & (weight != 0.0)
    usable = freq.is_not_null() & (freq >= 0.0) & (freq <= 1.0)
    return matched, usable, pl.col("is_maf_filled").not_()


def _polars_matched_term_exprs() -> list[pl.Expr]:
    """Aggregates ``mt_mean``, ``mt_variance``, ``mt_n_with``, ``mt_n_missing`` for the main select."""
    weight = pl.col("effect_weight")
    freq = pl.col("allelefrequency_effect")
    scale = pl.col("_dose_scale").cast(pl.Float64)
    copies = pl.col("_ploidy").cast(pl.Float64)
    matched, usable, genotyped = _polars_matched_term_predicates()
    # A dominant or recessive term is a Bernoulli dose (diploid, Hardy–Weinberg):
    # P(at least one copy) = 1 - (1 - f)^2, P(two copies) = f^2 (#23).
    formula = pl.col("_formula")
    bernoulli = (
        pl.when(formula == FORMULA_DOMINANT).then(1.0 - (1.0 - freq).pow(2)).otherwise(freq.pow(2))
    )
    additive = formula == FORMULA_ADDITIVE
    term_mean = pl.when(additive).then(weight * scale * copies * freq).otherwise(weight * bernoulli)
    term_variance = (
        pl.when(additive)
        .then(weight.pow(2) * scale.pow(2) * copies * freq * (1.0 - freq))
        .otherwise(weight.pow(2) * bernoulli * (1.0 - bernoulli))
    )
    return [
        pl.when(matched & usable).then(term_mean).otherwise(0.0).sum().alias("mt_mean"),
        pl.when(matched & usable & genotyped)
        .then(term_variance)
        .otherwise(0.0)
        .sum()
        .alias("mt_variance"),
        (matched & usable).cast(pl.Int64).sum().alias("mt_n_with"),
        (matched & usable.not_()).cast(pl.Int64).sum().alias("mt_n_missing"),
    ]


def _polars_matched_term_sums(
    agg: pl.DataFrame, joined: pl.LazyFrame, multi_row_sites: pl.DataFrame
) -> _MatchedTermSums:
    """:class:`_MatchedTermSums` from the main select's ``mt_*`` columns.

    The shared-site pass reads ``joined`` again only when the scoring file lists a
    site on more than one row.
    """
    matched, _, genotyped = _polars_matched_term_predicates()
    shared: dict[str, int] = {}
    if multi_row_sites.height:
        counts = (
            joined.filter(matched & genotyped)
            .join(
                multi_row_sites.lazy(),
                left_on=["chr_name_norm", "chr_pos_norm"],
                right_on=["chrom", "pos"],
                how="semi",
            )
            .group_by("chr_name_norm", "chr_pos_norm")
            .agg(pl.len().alias("_n"))
            .collect()
        )
        shared = {f"{c}:{p}": int(n) for c, p, n in counts.iter_rows()}
    return _MatchedTermSums(
        mean=float(agg["mt_mean"][0] or 0.0),
        variance=float(agg["mt_variance"][0] or 0.0),
        n_with_frequency=int(agg["mt_n_with"][0] or 0),
        n_missing_frequency=int(agg["mt_n_missing"][0] or 0),
        shared_sites=shared,
    )


def _multi_row_sites(scoring_norm: pl.LazyFrame) -> pl.DataFrame:
    """Sites (``chrom``, ``pos``) the scoring file lists on more than one row."""
    return (
        scoring_norm.group_by("chr_name_norm", "chr_pos_norm")
        .agg(pl.len().alias("_n"))
        .filter(pl.col("_n") > 1)
        .select(pl.col("chr_name_norm").alias("chrom"), pl.col("chr_pos_norm").alias("pos"))
        .collect()
    )


def _callable_positions(reference_restoration: RestorationScope | None) -> pl.LazyFrame | None:
    """The strict contract's callable set: unique ``(chrom, pos)``, or None without one.

    Only a caller-supplied set counts (``check_scoring_contract`` has refused ``True``
    and a ``Chip``).
    """
    if reference_restoration is None or reference_restoration is False:
        return None
    if isinstance(reference_restoration, pl.DataFrame):
        return reference_restoration.lazy().pipe(_select_chrom_pos)
    if isinstance(reference_restoration, (str, Path)) and not isinstance(reference_restoration, Chip):
        return pl.scan_parquet(reference_restoration).pipe(_select_chrom_pos)
    raise ValueError(f"Unsupported callable set for the strict contract: {reference_restoration!r}")


def _add_callable_flag(scoring_norm: pl.LazyFrame, positions: pl.LazyFrame | None) -> pl.LazyFrame:
    """``_in_callable`` per scoring row: its ``(chrom, pos)`` is in the callable set.

    The set is first reduced to the scoring positions (a semi-join), so the lookup
    joined back holds at most one row per scoring position, as in
    ``_apply_reference_resolution``.
    """
    if positions is None:
        return scoring_norm.with_columns(pl.lit(False).alias("_in_callable"))
    scoring_positions = scoring_norm.select(
        pl.col("chr_name_norm").alias("chrom"), pl.col("chr_pos_norm").alias("pos")
    ).unique()
    in_set = (
        positions.join(scoring_positions, on=["chrom", "pos"], how="semi")
        .with_columns(pl.lit(True).alias("_in_callable"))
        .collect()
    )
    return scoring_norm.join(
        in_set.lazy(),
        left_on=["chr_name_norm", "chr_pos_norm"],
        right_on=["chrom", "pos"],
        how="left",
    ).with_columns(pl.col("_in_callable").fill_null(False))


def _resolve_reference_universe(
    *,
    reference_universe: ReferenceUniverse | None,
    reference_universe_path: Path | str | None,
    reference_restoration: RestorationScope,
    resolved_mode: GenotypeInputMode,
    genome_build: str,
    cache_dir: Path,
    any_mode: bool = False,
) -> ReferenceUniverse | None:
    """Resolve the effective :class:`ReferenceUniverse` for one compute call.

    Restoration only engages in ``variant_only`` mode. A pre-built
    ``reference_universe`` handle takes precedence (dependency injection — the
    scope is already baked in). Otherwise, when restoration is requested and a
    universe path is available, the universe is parsed once from that path (this
    fallback is what keeps the un-injected single-call path correct, though it
    re-parses per call — inject a handle to avoid that). Returns ``None`` when
    restoration is off or unavailable. ``any_mode`` resolves it in the other modes too,
    for a caller that reads which rows the curves counted and fills nothing there.
    """
    if resolved_mode != GenotypeInputMode.VARIANT_ONLY and not any_mode:
        return None
    if reference_universe is not None:
        return reference_universe
    if reference_restoration is False or reference_universe_path is None:
        return None
    scope = _normalize_restoration_scope(reference_restoration, cache_dir, genome_build)
    if scope is False:
        return None
    sub = scope if isinstance(scope, pl.LazyFrame) else None
    return prepare_reference_universe(
        reference_universe_path, genome_build=genome_build, scope=sub
    )


def _in_par_x_sql(chrom: str, pos: str, genome_build: str) -> str:
    regions = PAR_REGIONS.get(genome_build, PAR_REGIONS["GRCh38"])["X"]
    return f"({chrom} = 'X' AND ({' OR '.join(f'{pos} BETWEEN {a} AND {b}' for a, b in regions)}))"


def _apply_reference_resolution(
    scoring_norm: pl.LazyFrame,
    universe: ReferenceUniverse | None,
    *,
    fill: bool = True,
) -> pl.LazyFrame:
    """Fill a missing ``reference_allele`` from a prepared :class:`ReferenceUniverse`.

    ``universe`` holds the REF set and its scope (whole universe for WGS, chip ∩
    universe for arrays). ``None`` means restoration is off; ``fill=False`` fills
    nothing and only marks the rows below.

    Adds a ``ref_resolved_source`` column (``panel``/``fasta``/null) for accounting;
    the column is always present so downstream aggregation can reference it. Only
    positions whose ``reference_allele`` was null/empty are filled; existing values win.

    Adds ``_outside_panel`` too: True for a row no reference curve counted (#24, point 2),
    by the rule in :func:`_duckdb_scoring_relation`, whose polars twin this is. That
    function joins in SQL so neither side is hashed on the Python heap; prefer the
    DuckDB engine when restoration is on.

    The universe is first reduced (via a semi-join) to the scoring positions, so the
    small scoring side is hashed, not the 34M-row universe.
    """
    schema = scoring_norm.collect_schema().names()
    if universe is None:
        return scoring_norm.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("ref_resolved_source"), pl.lit(False).alias("_outside_panel"),
            pl.lit(None, dtype=pl.Utf8).alias("_panel_ref"), pl.col("effect_is_snv").alias("_panel_snv"),
        )

    place = ["_u_chrom", "_u_pos"]
    # Hash the small scoring side: reduce the universe to scoring positions first.
    scoring_positions = scoring_norm.select(
        pl.col("chr_name_norm").alias("_u_chrom"), pl.col("chr_pos_norm").alias("_u_pos")
    ).unique()
    source = pl.scan_parquet(universe.source_path) if universe.source_path is not None else universe.frame
    lookup = source.select(
        pl.col("chrom").alias("_u_chrom"), pl.col("pos").cast(pl.Int64).alias("_u_pos"),
        pl.col("ref").alias("_u_ref"), pl.col("ref_source").alias("_u_src"),
    ).join(scoring_positions, on=place, how="semi").collect()
    joined = scoring_norm.join(
        lookup.lazy(), left_on=["chr_name_norm", "chr_pos_norm"], right_on=place, how="left", maintain_order="left",
    )
    if universe.scope_frame is None:
        joined = joined.with_columns(pl.lit(fill).alias("_in_scope"))
    else:
        scope = universe.scope_frame.select(
            pl.col("chrom").alias("_u_chrom"), pl.col("pos").alias("_u_pos"), pl.lit(fill).alias("_in_scope")
        ).unique()
        joined = joined.join(
            scope, left_on=["chr_name_norm", "chr_pos_norm"], right_on=place, how="left", maintain_order="left",
        ).with_columns(pl.col("_in_scope").fill_null(False))

    row_ref, outside, panel_ref = pl.lit(None, dtype=pl.Utf8), pl.lit(False), pl.lit(None, dtype=pl.Utf8)
    panel_snv = pl.col("effect_is_snv")
    if universe.panel_rows_path is not None:
        rows = pl.scan_parquet(universe.panel_rows_path).join(
            scoring_positions, left_on=["chrom", "pos"], right_on=place, how="semi"
        ).collect()
        keys = {
            "chr_name_norm": pl.col("chrom"), "chr_pos_norm": pl.col("pos"), "_r_effect": pl.col("effect_allele"),
            "_r_other": pl.col("other_allele"), "_r_candidates": pl.col("other_candidates"), "_r_has": pl.col("has_other"),
        }
        other = pl.col("other_allele") if "other_allele" in schema else pl.lit(None, dtype=pl.Utf8)
        joined = (
            joined.with_columns(
                pl.col("effect_allele").str.to_uppercase().alias("_r_effect"),
                other.str.to_uppercase().alias("_r_other"),
                pl.col("other_candidates").str.to_uppercase().alias("_r_candidates"),
                pl.col("_has_other").alias("_r_has"),
            )
            .join(
                rows.lazy().select(pl.col("ref").alias("_r_ref"), pl.col("matched").alias("_r_matched"),
                                   pl.col("counted_snv").alias("_r_snv"), **keys),
                on=list(keys), how="left", nulls_equal=True, maintain_order="left",
            )
            .join(
                rows.lazy().select("chrom", "pos", pl.lit(True).alias("_r_place")).unique(),
                left_on=["chr_name_norm", "chr_pos_norm"], right_on=["chrom", "pos"], how="left", maintain_order="left",
            )
        )
        regions = PAR_REGIONS.get(universe.genome_build, PAR_REGIONS["GRCh38"])["X"]
        in_par = (pl.col("chr_name_norm") == "X") & pl.any_horizontal(
            pl.col("chr_pos_norm").is_between(start, end) for start, end in regions
        )
        row_ref = pl.col("_r_ref")
        panel_snv = pl.coalesce("_r_snv", "effect_is_snv")
        panel_ref = (
            pl.when(pl.col("_r_matched")).then("_r_ref")
            .when(pl.col("_r_matched").is_null() & (pl.col("_u_src") == "panel")).then("_u_ref")
        )
        outside = pl.coalesce(
            pl.col("_r_matched").not_(),
            pl.col("_u_src").is_in(_NOT_A_PANEL_REF) & in_par.not_() & pl.col("_r_place").is_null(),
            pl.lit(False),
        )

    ref_unknown = pl.col("reference_allele").is_null() | (pl.col("reference_allele").str.len_chars() == 0)
    found = pl.coalesce(row_ref, "_u_ref")
    fill_mask = ref_unknown & found.is_not_null() & pl.col("_in_scope")
    source_name = pl.when(row_ref.is_not_null()).then(pl.lit("panel")).otherwise("_u_src")
    return joined.with_columns(
        pl.when(fill_mask).then(found).otherwise(pl.col("reference_allele")).alias("reference_allele"),
        pl.when(fill_mask).then(source_name).otherwise(pl.lit(None, dtype=pl.Utf8)).alias("ref_resolved_source"),
        outside.alias("_outside_panel"),
        panel_ref.alias("_panel_ref"),
        panel_snv.alias("_panel_snv"),
    ).drop(
        "_u_ref", "_u_src", "_in_scope", "_r_ref", "_r_matched", "_r_snv", "_r_place", "_r_effect", "_r_other",
        "_r_candidates", "_r_has", strict=False,
    )


def _panel_score_fields(
    universe: ReferenceUniverse | None, score: float, panel_score: float, n_outside: int, mass_outside: float,
    n_reread: int,
) -> dict[str, float | int | None]:
    """The ``PRSResult`` fields of the sum a reference curve is compared with (#24, point 2).

    None without the per-row panel table: a place alone does not say whether the panel
    holds the row. With nothing left out or read otherwise it is the score itself, to the last digit.
    """
    if universe is None or universe.panel_rows_path is None:
        return {"panel_score": None, "variants_outside_panel": None, "weight_mass_outside_panel": None}
    return {
        "panel_score": panel_score if n_outside or n_reread else score,
        "variants_outside_panel": n_outside,
        "weight_mass_outside_panel": mass_outside,
    }


def _assert_sample_build_matches(
    sample_build: str | None, genome_build: str, pgs_id: str
) -> None:
    """Guard against the silent cross-build dead-end.

    When the caller knows the sample's genome build and it differs from the build
    the scoring file is in, a join on ``(chrom, pos)`` would silently match ~0
    variants and return a meaningless score. Raise a clear error instead. A no-op
    when ``sample_build`` is None (build unknown) — never guesses.
    """
    if sample_build is None:
        return
    from just_prs.cleanup import BUILD_NORMALIZATION

    s = BUILD_NORMALIZATION.get(sample_build, sample_build)
    g = BUILD_NORMALIZATION.get(genome_build, genome_build)
    if s != g:
        raise ValueError(
            f"Genome-build mismatch for {pgs_id}: sample genotypes are {sample_build!r} "
            f"but scoring is {genome_build!r}. Matching on (chrom,pos) across builds would "
            f"silently score ~0 variants. Lift the sample to {genome_build} first — e.g. "
            f"compute_array_prs(..., target_build={genome_build!r}) for arrays, or "
            f"just_prs.liftover.lift_frame(...) for a VCF — or pass the matching build."
        )


def _count_rows_and_flips(scoring_norm: pl.LazyFrame) -> tuple[int, int]:
    """Scoring rows and strand-flipped rows (``strand.apply_strand_flips``), in one pass."""
    counts = scoring_norm.select(
        pl.len().alias("n"), pl.col("strand_flipped").cast(pl.Int64).sum().alias("flipped")
    ).collect()
    return int(counts["n"][0]), int(counts["flipped"][0] or 0)


def compute_prs(
    vcf_path: Path | str,
    scoring_file: Path | pl.LazyFrame | str,
    genome_build: str = "GRCh38",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    pgs_id: str = "unknown",
    trait_reported: str | None = None,
    genotypes_lf: pl.LazyFrame | None = None,
    genotype_input_mode: str | GenotypeInputMode = GenotypeInputMode.AUTO,
    maf_fill: bool = False,
    reference_restoration: RestorationScope = False,
    reference_universe_path: Path | str | None = None,
    reference_universe: ReferenceUniverse | None = None,
    sample_build: str | None = None,
    sample_karyotype: Karyotype | KaryotypeCall | str | None = None,
    x_coding: XChromosomeCoding | str = XChromosomeCoding.COPIES,
    strand_flips: StrandFlips | None = None,
    scoring_contract: ScoringContract | str = ScoringContract.DEFAULT,
) -> PRSResult:
    """Compute a polygenic risk score for a single VCF against a scoring file.

    Algorithm:
    1. Read genotypes from VCF (chrom, pos, ref, alt, GT)
    2. Parse/load scoring file (chr_name, chr_position, effect_allele, effect_weight)
    3. Normalize chromosome names (strip 'chr' prefix)
    4. Inner join on (chrom == chr_name, pos == chr_position)
    5. Compute dosage of effect allele from GT
    6. PRS = sum(effect_weight * dosage)
    7. If allelefrequency_effect is present, compute theoretical mean/SD
       and estimate population percentile.

    Args:
        vcf_path: Path to VCF file (ignored when *genotypes_lf* is provided)
        scoring_file: Path to scoring file, PGS ID string, or pre-loaded LazyFrame
        genome_build: Genome build for downloading scoring files
        cache_dir: Cache directory for downloaded scoring files
        pgs_id: PGS ID for result labeling
        trait_reported: Trait name for result labeling
        genotypes_lf: Pre-built genotypes LazyFrame with columns
            ``chrom, pos, ref, alt, GT`` (``start`` is accepted as an
            alias for ``pos``).  When provided, *vcf_path* is not read —
            useful for passing a normalized parquet via
            ``pl.scan_parquet()``.
        genotype_input_mode: How absent scoring loci are interpreted:
            ``auto`` (default), ``variant_only``, ``all_sites``, or
            ``plink_present_only``.
        maf_fill: When True and the scoring file has ``allelefrequency_effect``,
            substitute ``dosage = 2 * MAF`` for absent variants that would
            otherwise be unscorable and for places the file has but could not
            read (``./.``). Tracked as ``variants_maf_filled``.
        sample_karyotype: XX / XY / XXY / X0 / ``unknown``, or a
            ``KaryotypeCall``. ``None`` (default) infers it from the genotypes
            (``just_prs.karyotype``); ``unknown`` scores every GT as written.
        x_coding: ``copies`` (default: a man's X allele counts once) or
            ``dosage_compensation`` (0..2, PLINK2 ``--xchr-model 2`` parity).
        strand_flips: The strand-flip table (``just_prs.strand``; a DataFrame,
            LazyFrame or parquet path of ``strand_flips[_<build>].parquet``). Rows of
            this ``pgs_id`` listed there are complemented before restoration and
            matching. ``None`` (default) flips nothing; nothing is fetched here.
        scoring_contract: ``default`` (the behaviour above) or ``strict``
            (AGENTS.md, "Strict scoring contract"): in variant-only mode an absent
            row is hom-ref only inside the caller-supplied callable set passed as
            ``reference_restoration`` (a ``Path`` or ``pl.DataFrame``), with a known
            REF and no incompatible record; counted in ``variants_callable_reference``.
            ``maf_fill=True``, ``reference_restoration=True`` or a ``Chip`` raise.

    Returns:
        PRSResult with computed score, match statistics, and optionally
        theoretical distribution stats and percentile.
    """
    contract = check_scoring_contract(
        scoring_contract, maf_fill=maf_fill, reference_restoration=reference_restoration
    )
    strict = contract is ScoringContract.STRICT
    _assert_sample_build_matches(sample_build, genome_build, pgs_id)
    with start_action(
        action_type="prs:compute",
        vcf_path=str(vcf_path),
        pgs_id=pgs_id,
        genome_build=genome_build,
    ):
        genotypes_file = vcf_path if genotypes_lf is None else None
        if genotypes_lf is None:
            genotypes_lf = read_genotypes(vcf_path)
        else:
            genotypes_lf = _normalize_genotype_columns(genotypes_lf)
        scoring_lf = _resolve_scoring(scoring_file, genome_build, cache_dir)
        formula = _scoring_formula(scoring_file, scoring_lf, genome_build, cache_dir, pgs_id)
        model_flags = formula.flags
        scoring_norm = apply_strand_flips(
            _normalize_scoring_columns(scoring_lf), flips_for_score(strand_flips, pgs_id)
        )

        schema_names = scoring_norm.collect_schema().names()
        variants_total, variants_strand_flipped = _count_rows_and_flips(scoring_norm)
        resolved_mode = _resolve_genotype_input_mode(genotype_input_mode, genotypes_lf)

        # Reference-allele resolution only affects the variant-only absent-locus
        # path; in other modes absent loci are never imputed hom-ref. A prepared
        # universe handle (dependency injection) is reused as-is; otherwise it is
        # parsed once from reference_universe_path.
        ref_universe = _resolve_reference_universe(
            reference_universe=reference_universe,
            reference_universe_path=reference_universe_path,
            reference_restoration=reference_restoration,
            resolved_mode=resolved_mode,
            genome_build=genome_build,
            cache_dir=cache_dir,
            any_mode=True,
        )
        scoring_norm = _apply_reference_resolution(
            scoring_norm, ref_universe, fill=resolved_mode == GenotypeInputMode.VARIANT_ONLY
        )
        karyotype = resolve_karyotype(
            sample_karyotype,
            genotypes_lf=genotypes_lf,
            genotypes_parquet=genotypes_file,
            genome_build=genome_build,
        )
        scoring_norm = _add_ploidy_columns(scoring_norm, karyotype, genome_build, x_coding)
        if strict:
            scoring_norm = _add_callable_flag(scoring_norm, _callable_positions(reference_restoration))

        joined = _match_genotypes_polars(scoring_norm, genotypes_lf, resolved_mode)
        joined = joined.with_columns(
            pl.col("GT").is_not_null().alias("is_present"),
            (_gt_no_call_expr() | pl.col("is_ploidy_conflict")).alias("is_no_call"),
        )

        dosage_weight = DOSAGE_WEIGHT_COLUMNS[0] in schema_names
        has_maf_col = "allelefrequency_effect" in schema_names
        do_maf_fill = maf_fill and has_maf_col and not dosage_weight

        # Per-variant weight mass for C_wt (weight-mass coverage). Standard additive
        # scores use |effect_weight|; per-dosage (GenoBoost) scores have no single beta,
        # so use the largest absolute per-dosage weight as the mass surrogate.
        if dosage_weight:
            variant_mass_expr = pl.max_horizontal(
                pl.col("dosage_0_weight").abs(),
                pl.col("dosage_1_weight").abs(),
                pl.col("dosage_2_weight").abs(),
            )
        else:
            variant_mass_expr = pl.col("effect_weight").abs()
        weight_mass_total = float(
            scoring_norm.select(variant_mass_expr.sum().alias("m")).collect().item() or 0.0
        )

        if resolved_mode == GenotypeInputMode.VARIANT_ONLY and strict:
            # Strict: an absent row is hom-ref only inside the callable set, with a
            # known REF and no incompatible record at its position; else missing.
            ref_known = _reference_usable_expr()
            callable_reference = (
                pl.col("is_present").not_()
                & pl.col("is_allele_mismatch").not_()
                & pl.col("_in_callable")
                & ref_known
            )
            dosage_chain = (
                pl.when(pl.col("is_present") & pl.col("is_no_call").not_())
                .then(pl.col("dosage"))
                .when(callable_reference & (pl.col("effect_allele") == pl.col("reference_allele")))
                .then(pl.col("_ploidy").cast(pl.Int64))
                .when(callable_reference)
                .then(pl.lit(0))
                .otherwise(pl.lit(None, dtype=pl.Float64))
            )
            joined = joined.with_columns(
                (dosage_chain * pl.col("_dose_scale")).alias("resolved_dosage"),
                pl.lit(False).alias("is_maf_filled"),
                callable_reference.alias("is_callable_reference"),
            )
        elif resolved_mode == GenotypeInputMode.VARIANT_ONLY:
            ref_known = _reference_usable_expr()
            absent = pl.col("is_present").not_()
            frequency = pl.col("allelefrequency_effect")
            unreadable = (
                pl.col("is_present") & pl.col("is_no_call") & pl.col("is_ploidy_conflict").not_() & (pl.col("_ploidy") > 0)
            )
            fillable = ((absent & ref_known.not_()) | unreadable) & _formula_one_copy_expr().not_()

            dosage_chain = (
                pl.when(pl.col("is_present") & pl.col("is_no_call").not_())
                .then(pl.col("dosage"))
                .when(absent & ref_known & (pl.col("effect_allele") == pl.col("reference_allele")))
                .then(pl.col("_ploidy").cast(pl.Int64))
                .when(absent & ref_known)
                .then(pl.lit(0))
            )
            if do_maf_fill:
                maf_filled = (fillable & (frequency > 0.0) & (frequency < 1.0)).fill_null(False)
                dosage_chain = dosage_chain.when(maf_filled).then((pl.col("_ploidy") * frequency).cast(pl.Float64))
            dosage_chain = dosage_chain.otherwise(pl.lit(None, dtype=pl.Float64))

            joined = joined.with_columns((dosage_chain * pl.col("_dose_scale")).alias("resolved_dosage"))

            if do_maf_fill:
                joined = joined.with_columns(maf_filled.alias("is_maf_filled"))
            else:
                joined = joined.with_columns(pl.lit(False).alias("is_maf_filled"))
        else:
            joined = joined.with_columns(
                pl.when(pl.col("is_no_call"))
                .then(pl.lit(None, dtype=pl.Int64))
                .otherwise(pl.col("dosage") * pl.col("_dose_scale"))
                .alias("resolved_dosage"),
                pl.lit(False).alias("is_maf_filled"),
            )

        # The dose the reference curve would give this person (#24), as _DUCKDB_PANEL_DOSAGE.
        joined = joined.with_columns(
            pl.when(pl.col("resolved_dosage").is_null() | pl.col("is_maf_filled") | pl.col("panel_copies").is_null())
            .then("resolved_dosage")
            .when(pl.col("effect_allele") == pl.col("_panel_ref"))
            .then((pl.col("_ploidy").cast(pl.Int64) - pl.col("panel_copies")).clip(0) * pl.col("_dose_scale"))
            .otherwise(pl.col("panel_copies") * pl.col("_dose_scale"))
            .alias("panel_dosage")
        )
        # Dominant / recessive rows (#23): the dose under the row's formula.
        joined = joined.with_columns(
            _formula_dose_expr(has_maf_col), _formula_dose_expr(has_maf_col, "panel_dosage")
        )

        def weighted(dose: str) -> pl.Expr:
            if not dosage_weight:
                return pl.col("effect_weight") * pl.col(dose).fill_null(0)
            return (
                pl.when(pl.col(dose) == 0).then(pl.col("dosage_0_weight"))
                .when(pl.col(dose) == 1).then(pl.col("dosage_1_weight"))
                .when(pl.col(dose) == 2).then(pl.col("dosage_2_weight"))
                .otherwise(pl.lit(0.0))
            )

        joined = joined.with_columns(
            weighted("resolved_dosage").alias("weighted_dosage"), weighted("panel_dosage").alias("panel_weighted")
        )

        absent_expr = pl.col("is_present").not_() & pl.lit(resolved_mode == GenotypeInputMode.VARIANT_ONLY)
        ref_known_expr = _reference_usable_expr()
        if strict:
            if "is_callable_reference" not in joined.collect_schema().names():
                joined = joined.with_columns(pl.lit(False).alias("is_callable_reference"))
            callable_expr = pl.col("is_callable_reference")
            # Under strict no absent row is assumed hom-ref; every absent row without
            # a callable reference is unscorable, and the REF-tier counts cover only
            # rows actually given a callable reference.
            assumed_expr = pl.lit(False)
            unscorable_expr = absent_expr & callable_expr.not_()
            resolved_tier_expr = callable_expr
        else:
            callable_expr = pl.lit(False)
            assumed_expr = absent_expr & ref_known_expr
            unscorable_expr = absent_expr & ref_known_expr.not_() & pl.col("is_maf_filled").not_()
            resolved_tier_expr = absent_expr
        stats_on = has_maf_col and not dosage_weight
        agg = joined.select(
            pl.col("is_present").cast(pl.Int64).sum().alias("variants_observed"),
            (pl.col("is_present") & pl.col("is_no_call").not_()).cast(pl.Int64).sum().alias("observed_called"),
            assumed_expr.cast(pl.Int64).sum().alias("variants_assumed_hom_ref"),
            unscorable_expr.cast(pl.Int64).sum().alias("variants_unscorable_absent"),
            callable_expr.cast(pl.Int64).sum().alias("variants_callable_reference"),
            (pl.col("is_present") & pl.col("is_no_call")).cast(pl.Int64).sum().alias("variants_no_call"),
            pl.col("is_allele_mismatch").cast(pl.Int64).sum().alias("variants_allele_mismatch"),
            (pl.col("is_present") & pl.col("is_ploidy_conflict")).cast(pl.Int64).sum().alias("variants_ploidy_conflict"),
            (pl.col("resolved_dosage").is_not_null() & (pl.col("_ploidy") != 2)).cast(pl.Int64).sum().alias("variants_hemizygous"),
            (pl.col("resolved_dosage").is_not_null() & (pl.col("_ploidy") != 2) & (pl.col("_dose_scale") == 1))
            .cast(pl.Int64).sum().alias("variants_counted_once"),
            pl.col("is_maf_filled").cast(pl.Int64).sum().alias("variants_maf_filled"),
            (resolved_tier_expr & (pl.col("ref_resolved_source") == "panel")).cast(pl.Int64).sum().alias("variants_ref_resolved_panel"),
            (resolved_tier_expr & (pl.col("ref_resolved_source") == "fasta")).cast(pl.Int64).sum().alias("variants_ref_resolved_fasta"),
            pl.col("weighted_dosage").sum().alias("prs_score"),
            pl.col("panel_weighted").filter(pl.col("_outside_panel").not_()).sum().alias("panel_score"),
            (pl.col("_outside_panel").not_() & pl.col("panel_dosage").ne_missing(pl.col("resolved_dosage")))
            .sum().alias("rows_reread"),
            (pl.col("_outside_panel") & pl.col("resolved_dosage").is_not_null()).cast(pl.Int64).sum().alias("variants_outside_panel"),
            variant_mass_expr.filter(pl.col("_outside_panel") & pl.col("resolved_dosage").is_not_null())
            .sum().alias("weight_mass_outside_panel"),
            (
                # A frequency-filled locus has an expected dose, not a genotype:
                # its weight is not covered.
                pl.when(pl.col("resolved_dosage").is_not_null() & pl.col("is_maf_filled").not_())
                .then(variant_mass_expr)
                .otherwise(0.0)
            ).sum().alias("weight_mass_matched"),
            # A4/B4: the theoretical statistics sum over the terms the score sums.
            *(_polars_matched_term_exprs() if stats_on else []),
        ).collect()

        variants_observed = int(agg["variants_observed"][0] or 0)
        variants_assumed_hom_ref = int(agg["variants_assumed_hom_ref"][0] or 0)
        variants_unscorable_absent = int(agg["variants_unscorable_absent"][0] or 0)
        variants_no_call = int(agg["variants_no_call"][0] or 0)
        variants_allele_mismatch = int(agg["variants_allele_mismatch"][0] or 0)
        variants_ploidy_conflict = int(agg["variants_ploidy_conflict"][0] or 0)
        variants_hemizygous = int(agg["variants_hemizygous"][0] or 0)
        variants_counted_once = int(agg["variants_counted_once"][0] or 0)
        variants_maf_filled = int(agg["variants_maf_filled"][0] or 0)
        variants_ref_resolved_panel = int(agg["variants_ref_resolved_panel"][0] or 0)
        variants_ref_resolved_fasta = int(agg["variants_ref_resolved_fasta"][0] or 0)
        variants_callable_reference = int(agg["variants_callable_reference"][0] or 0)
        variants_matched = (
            int(agg["observed_called"][0] or 0)
            + variants_assumed_hom_ref
            + variants_maf_filled
            + variants_callable_reference
        )

        if variants_matched == 0:
            prs_score = 0.0
        else:
            prs_score = float(agg["prs_score"][0] or 0.0)

        panel_fields = _panel_score_fields(
            ref_universe, prs_score, float(agg["panel_score"][0] or 0.0),
            int(agg["variants_outside_panel"][0] or 0), float(agg["weight_mass_outside_panel"][0] or 0.0),
            int(agg["rows_reread"][0] or 0),
        )

        match_rate = variants_matched / variants_total if variants_total > 0 else 0.0
        weight_mass_matched = float(agg["weight_mass_matched"][0] or 0.0)
        weight_mass_coverage = (
            # Two float sums over the same rows can differ in the last digit.
            min(weight_mass_matched / weight_mass_total, 1.0) if weight_mass_total > 0 else None
        )

        theoretical_mean: float | None = None
        theoretical_std: float | None = None
        percentile: float | None = None
        percentile_method: str | None = None
        z_score: float | None = None
        reference_mean: float | None = None
        reference_std: float | None = None
        theoretical_basis: str | None = None
        # Both contracts (A4, B4): the statistics cover exactly the terms the sum
        # covers, so an absent row the score could not count moves neither.
        has_freqs = has_maf_col
        matched_stats = _matched_terms_statistics(
            _polars_matched_term_sums(agg, joined, _multi_row_sites(scoring_norm)) if stats_on else None,
            pgs_id=pgs_id, dosage_weight=dosage_weight,
            approximated_strict=strict and formula.status == FormulaStatus.APPROXIMATED,
            has_frequency_column=has_maf_col,
        )
        if matched_stats is not None:
            theoretical_mean, theoretical_std = matched_stats
            theoretical_basis = MATCHED_TERMS_BASIS
            if theoretical_std > 0:
                z_score = (prs_score - theoretical_mean) / theoretical_std
                percentile = round(_norm_cdf(z_score) * 100.0, 2)
                percentile_method = MATCHED_TERMS_PERCENTILE_METHOD if strict else "theoretical"
                reference_mean = theoretical_mean
                reference_std = theoretical_std
            log_message(
                message_type="prs:theoretical_stats",
                pgs_id=pgs_id,
                variants_total=variants_total,
                theoretical_mean=theoretical_mean,
                theoretical_std=theoretical_std,
                percentile=percentile,
            )

        detected_build, build_mismatch = _detect_build_mismatch(vcf_path, genome_build)

        return PRSResult(
            pgs_id=pgs_id,
            score=prs_score,
            variants_matched=variants_matched,
            variants_total=int(variants_total),
            match_rate=float(match_rate),
            variants_observed=variants_observed,
            variants_assumed_hom_ref=variants_assumed_hom_ref,
            variants_unscorable_absent=variants_unscorable_absent,
            variants_no_call=variants_no_call,
            variants_allele_mismatch=variants_allele_mismatch,
            variants_ploidy_conflict=variants_ploidy_conflict,
            variants_maf_filled=variants_maf_filled,
            variants_callable_reference=variants_callable_reference,
            variants_ref_resolved_panel=variants_ref_resolved_panel,
            variants_ref_resolved_fasta=variants_ref_resolved_fasta,
            variants_strand_flipped=variants_strand_flipped,
            weight_mass_matched=weight_mass_matched,
            weight_mass_total=weight_mass_total,
            weight_mass_coverage=weight_mass_coverage,
            **panel_fields,
            genotype_input_mode=resolved_mode.value,
            scoring_contract=contract.value,
            detected_genome_build=detected_build,
            build_mismatch=build_mismatch,
            trait_reported=trait_reported,
            has_allele_frequencies=has_freqs,
            theoretical_basis=theoretical_basis,
            model_flags=model_flags,
            formula_status=formula.status.value,
            formula_unsupported_terms=formula.unsupported_terms,
            formula_terms_modelled=formula.modelled_terms,
            **_karyotype_result_fields(karyotype, x_coding, variants_hemizygous, variants_counted_once),
            theoretical_mean=theoretical_mean,
            theoretical_std=theoretical_std,
            percentile=percentile,
            percentile_method=percentile_method,
            z_score=z_score,
            reference_mean=reference_mean,
            reference_std=reference_std,
        )


_DUCKDB_RECORD_ALTS_SQL = "string_split(replace(coalesce(g.alt, ''), ',', '|'), '|')"

_DUCKDB_OTHER_ALLELES_SQL = (
    "list_filter(string_split(coalesce(sr.other_candidates, ''), '/'),"
    " lambda o: o <> '' AND o <> sr.effect_allele)"
)

# CASE evaluates per row, so the list-based checks run only on indels,
# multi-allelic records and indel rows; a biallelic one-base record against an
# SNV row is decided by length. Mirrors vcf.allele_compatible_expr.
_DUCKDB_ALLELE_OK_SQL = f"""\
CASE
    WHEN g.GT IS NULL THEN FALSE
    WHEN g.ref = '.' AND g.alt = '.' THEN TRUE
    WHEN sr.effect_is_snv AND length(g.ref) = 1 AND length(g.alt) = 1 THEN TRUE
    ELSE COALESCE(CASE
        WHEN sr.effect_is_snv THEN
            length(g.ref) = 1 AND COALESCE(list_bool_or(list_transform(
                list_filter({_DUCKDB_RECORD_ALTS_SQL},
                            lambda a: a <> '' AND a <> '.' AND a <> '*' AND NOT starts_with(a, '<')),
                lambda a: length(a) = 1)), TRUE)
        ELSE
            list_contains(list_prepend(g.ref, {_DUCKDB_RECORD_ALTS_SQL}), sr.effect_allele)
            AND (len({_DUCKDB_OTHER_ALLELES_SQL}) = 0
                 OR len(list_distinct(list_prepend(g.ref, {_DUCKDB_RECORD_ALTS_SQL}))) < 2
                 OR list_has_any({_DUCKDB_OTHER_ALLELES_SQL}, list_prepend(g.ref, {_DUCKDB_RECORD_ALTS_SQL})))
    END, FALSE)
END"""


# A record's change without the letters both alleles end in, so CAAA>CAA (one allele of a
# record that joins several) is CA>C. Both alleles keep their first base: the place is theirs.
_DUCKDB_EVENT_MACRO = """
CREATE OR REPLACE TEMP MACRO prs_shared_end(ref, alt) AS list_max(list_filter(
    range(0, least(length(ref), length(alt))), lambda k: right(ref, k) = right(alt, k)));
CREATE OR REPLACE TEMP MACRO prs_event(ref, alt) AS CASE
    WHEN length(ref) = 1 OR length(alt) = 1 THEN ref || '>' || alt
    ELSE left(ref, length(ref) - prs_shared_end(ref, alt)) || '>' || left(alt, length(alt) - prs_shared_end(ref, alt))
END"""


def _event(ref: str, alt: str) -> tuple[str, str]:
    """``prs_event`` for the polars engine."""
    n = 0
    while n < min(len(ref), len(alt)) - 1 and ref[-1 - n] == alt[-1 - n]:
        n += 1
    return ref[: len(ref) - n], alt[: len(alt) - n]


def _record_events_sql() -> str:
    """Per record: ``_counted`` copies of the event the curve counted, ``_like_panel`` if its REF can be compared.

    The curve reads a row from one panel record: its dose is the copies of that record's ALT,
    or 2 minus them. The letters alone do not say which record: at a repeat the panel can hold
    both T>TTTTA and TTTTA>T, and a person with the deletion is 0/0 in the insertion's record
    (#24). So a person's allele counts only when it is the same change from the same REF.
    A row whose file names no other allele, on its REF, loses a copy to every ALT of its own
    kind (SNV or not) from that REF, as ``reference._count_rows_once`` subtracts them;
    ``_panel_snv`` is the kind of the record the curve counted, not of the row's letters.

    A record whose ``ref`` is not a REF (a consumer array writes the two observed letters)
    cannot be compared; its row keeps the dose the score uses.
    """
    def counted(index: str) -> str:
        alt = f"(CASE WHEN w._alleles IS NULL THEN w.g_alt ELSE w._alleles[{index} + 1] END)"
        event = f"prs_event(w.g_ref, {alt})"
        return f"""CASE
            WHEN NOT coalesce({index} > 0, FALSE) THEN 0
            WHEN w._panel_event IS NOT NULL THEN CAST(coalesce({event} = w._panel_event, FALSE) AS INTEGER)
            ELSE CAST(coalesce(
                NOT regexp_matches({alt}, '[<*.]') AND starts_with({event}, w._panel_ref || '>')
                AND (length({event}) = 3) = w._panel_snv, FALSE) AS INTEGER)
        END"""
    return f"""
        CASE WHEN w._gt_raw IS NOT NULL AND w._panel_ref IS NOT NULL
             THEN ({counted("w._i1")}) + (CASE WHEN w._ploidy = 2 THEN {counted("w._i2")} ELSE 0 END) END AS _counted,
        (w.g_ref <> w.g_alt AND (starts_with(w.g_ref, w._panel_ref) OR starts_with(w._panel_ref, w.g_ref))) AS _like_panel"""


def _duckdb_matched_sql(geno_from: str, *, keep_absent: bool, read_as_panel: bool = False) -> str:
    """``FROM`` clause giving one row per scoring row as alias ``s``.

    The DuckDB twin of ``_match_genotypes_polars`` (same rules, see
    ``vcf.allele_compatible_expr``). Besides the scoring columns, each row carries
    ``GT`` (null when absent or allele-mismatched), the record's ``g_ref`` /
    ``g_alt``, ``allele_mismatch``, ``gt_no_call`` and ``gt_dosage``. The GT is
    parsed once here: multi-allelic ALTs are split and a haploid call is one allele
    (``vcf.gt_allele_indices``). The scoring rows carry ``_ploidy``
    (``_add_ploidy_columns``): on a one-copy row a diploid-written hom counts once,
    and ``ploidy_conflict`` (a het there, or any call where there is no copy) is a
    no-call. ``keep_absent=False`` drops rows with
    no record at the position (the all-sites / PLINK present-only modes).
    ``read_as_panel`` adds ``panel_copies``, the copies of the event the reference curve
    counted over all the place's records (:func:`_record_events_sql`), null where unknown.
    """
    absent_filter = "" if keep_absent else " AND p._gt_raw IS NOT NULL"
    events = f", {_record_events_sql()}" if read_as_panel else ""
    over_records = """,
                        CASE WHEN bool_and(e._like_panel) OVER (PARTITION BY e._srow)
                             THEN sum(e._counted) OVER (PARTITION BY e._srow) END AS panel_copies""" if read_as_panel else ""
    drop_events = ", _counted, _like_panel" if read_as_panel else ""
    return f"""
        FROM (
            SELECT
                q.* EXCLUDE (_gt_raw, _allele_ok, _alleles, _i1, _i2, _haploid, _conflict),
                CASE WHEN q._allele_ok THEN q._gt_raw END AS GT,
                (q._gt_raw IS NOT NULL AND NOT q._allele_ok) AS allele_mismatch,
                q._conflict AS ploidy_conflict,
                (NOT q._allele_ok OR q._i1 IS NULL OR (q._i2 IS NULL AND NOT q._haploid) OR q._conflict) AS gt_no_call,
                (CASE
                    WHEN NOT q._allele_ok OR q._i1 IS NULL OR (q._i2 IS NULL AND NOT q._haploid) OR q._conflict THEN 0
                    WHEN q._alleles IS NULL THEN
                        CAST(COALESCE(CASE q._i1 WHEN 0 THEN q.g_ref WHEN 1 THEN q.g_alt END = q.effect_allele, FALSE) AS INTEGER)
                      + CAST(COALESCE(CASE q._i2 WHEN 0 THEN q.g_ref WHEN 1 THEN q.g_alt END = q.effect_allele, FALSE) AS INTEGER)
                    ELSE CAST(COALESCE(q._alleles[q._i1 + 1] = q.effect_allele, FALSE) AS INTEGER)
                       + CAST(COALESCE(q._alleles[q._i2 + 1] = q.effect_allele, FALSE) AS INTEGER)
                END) // (CASE WHEN q._ploidy = 1 AND q._i2 IS NOT NULL THEN 2 ELSE 1 END) AS gt_dosage
            FROM (
                SELECT
                    p.* EXCLUDE (_rn, _gt{drop_events}),
                    strpos(p._gt, '/') = 0 AS _haploid,
                    COALESCE(p._allele_ok AND p._i1 IS NOT NULL AND (
                        p._ploidy = 0 OR (p._ploidy = 1 AND p._i2 IS NOT NULL AND p._i1 <> p._i2)
                        OR (p._formula <> 0 AND p._ploidy <> 2)
                    ), FALSE) AS _conflict
                FROM (
                    SELECT
                        e.*,
                        row_number() OVER (
                            PARTITION BY e._srow
                            ORDER BY e._allele_ok DESC, e.g_ref NULLS LAST, e.g_alt NULLS LAST
                        ) AS _rn{over_records}
                    FROM (
                    SELECT w.*{events} FROM (
                    SELECT
                        m.*,
                        replace(m._gt_raw, '|', '/') AS _gt,
                        CASE WHEN contains(m.g_alt, '|') OR contains(m.g_alt, ',')
                             THEN list_prepend(m.g_ref, string_split(replace(m.g_alt, ',', '|'), '|'))
                        END AS _alleles,
                        TRY_CAST(split_part(_gt, '/', 1) AS BIGINT) AS _i1,
                        CASE WHEN strpos(_gt, '/') > 0 THEN TRY_CAST(split_part(_gt, '/', 2) AS BIGINT) END AS _i2
                    FROM (
                        SELECT
                            sr.*,
                            g.GT AS _gt_raw,
                            g.ref AS g_ref,
                            g.alt AS g_alt,
                            {_DUCKDB_ALLELE_OK_SQL} AS _allele_ok
                        FROM {_DUCKDB_SCORING_RELATION} sr
                        LEFT JOIN {geno_from} g
                          ON g.chrom = sr.chr_name_norm AND g.pos = sr.chr_pos_norm
                    ) m
                    ) w
                    ) e
                ) p
                WHERE p._rn = 1{absent_filter}
            ) q
        ) s
    """


_DUCKDB_DOSAGE_SQL = "s.gt_dosage"

_DUCKDB_NO_CALL_SQL = "s.gt_no_call"

# A known REF gives an absent row a hom-ref dose, except on a dominant or recessive
# row outside the diploid genome, which has no formula there (#23).
_DUCKDB_REFERENCE_KNOWN_SQL = """\
(s.reference_allele IS NOT NULL AND length(s.reference_allele) > 0 AND NOT (s._formula <> 0 AND s._ploidy <> 2))"""

def _with_formula_sql(dosage_sql: str, maf_filled_sql: str | None = None) -> str:
    """``dosage_sql`` under the row's ``_formula``: PLINK2 ``--score``'s dominant / recessive (#23).

    The twin of ``_formula_dose_expr``: additive rows keep the dose; a formula row is
    null off the diploid genome, ``min(d, 1)`` dominant, ``max(d - 1, 0)`` recessive,
    and a frequency-filled one (``maf_filled_sql``) its expected dose under
    Hardy–Weinberg. Written with ``CASE`` so a null dose stays null.
    """
    maf = "" if maf_filled_sql is None else f"""
    WHEN {maf_filled_sql} AND s._formula = {FORMULA_DOMINANT}
        THEN 1.0 - (1.0 - s.allelefrequency_effect) * (1.0 - s.allelefrequency_effect)
    WHEN {maf_filled_sql} THEN s.allelefrequency_effect * s.allelefrequency_effect"""
    return f"""\
CASE
    WHEN s._formula = {FORMULA_ADDITIVE} THEN ({dosage_sql})
    WHEN s._ploidy <> 2 THEN NULL{maf}
    WHEN s._formula = {FORMULA_DOMINANT} THEN CASE WHEN ({dosage_sql}) > 1 THEN 1 ELSE ({dosage_sql}) END
    ELSE CASE WHEN ({dosage_sql}) > 1 THEN ({dosage_sql}) - 1 WHEN ({dosage_sql}) IS NULL THEN NULL ELSE 0 END
END"""


_DUCKDB_RESOLVED_DOSAGE_PRESENT_ONLY = f"""\
CASE
    WHEN s.GT IS NULL OR {_DUCKDB_NO_CALL_SQL} THEN NULL
    ELSE ({_DUCKDB_DOSAGE_SQL})
END"""

_DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY = f"""\
CASE
    WHEN s.GT IS NOT NULL AND NOT ({_DUCKDB_NO_CALL_SQL}) THEN ({_DUCKDB_DOSAGE_SQL})
    WHEN s.GT IS NULL AND {_DUCKDB_REFERENCE_KNOWN_SQL} AND s.effect_allele = s.reference_allele THEN s._ploidy
    WHEN s.GT IS NULL AND {_DUCKDB_REFERENCE_KNOWN_SQL} THEN 0
    ELSE NULL
END"""

# Strict contract: an absent row is a callable reference only inside the caller's
# callable set (``_in_callable``), with a known REF and no incompatible record.
_DUCKDB_STRICT_CALLABLE_REFERENCE_SQL = f"""\
(s.GT IS NULL AND NOT s.allele_mismatch AND s._in_callable AND {_DUCKDB_REFERENCE_KNOWN_SQL})"""

_DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY_STRICT = f"""\
CASE
    WHEN s.GT IS NOT NULL AND NOT ({_DUCKDB_NO_CALL_SQL}) THEN ({_DUCKDB_DOSAGE_SQL})
    WHEN {_DUCKDB_STRICT_CALLABLE_REFERENCE_SQL} AND s.effect_allele = s.reference_allele THEN s._ploidy
    WHEN {_DUCKDB_STRICT_CALLABLE_REFERENCE_SQL} THEN 0
    ELSE NULL
END"""

_DUCKDB_CALLABLE_SCOPE = "callable_scope"

_DUCKDB_MAF_AVAILABLE_SQL = """\
(s.allelefrequency_effect IS NOT NULL AND s.allelefrequency_effect > 0.0 AND s.allelefrequency_effect < 1.0
 AND NOT (s._formula <> 0 AND s._ploidy <> 2))"""

# A place the file has and could not read. A call the karyotype forbids is a wrong
# call, not an unreadable one, and is never filled.
_DUCKDB_UNREADABLE_SQL = f"(s.GT IS NOT NULL AND {_DUCKDB_NO_CALL_SQL} AND NOT s.ploidy_conflict AND s._ploidy > 0)"

# The rows ``maf_fill`` gives the population's average dose, ploidy x frequency.
_DUCKDB_MAF_FILLED_SQL = f"""\
((s.GT IS NULL AND NOT ({_DUCKDB_REFERENCE_KNOWN_SQL}) OR {_DUCKDB_UNREADABLE_SQL}) AND {_DUCKDB_MAF_AVAILABLE_SQL})"""

_DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY_MAF = f"""\
CASE
    WHEN s.GT IS NOT NULL AND NOT ({_DUCKDB_NO_CALL_SQL}) THEN ({_DUCKDB_DOSAGE_SQL})
    WHEN s.GT IS NULL AND {_DUCKDB_REFERENCE_KNOWN_SQL} AND s.effect_allele = s.reference_allele THEN s._ploidy
    WHEN s.GT IS NULL AND {_DUCKDB_REFERENCE_KNOWN_SQL} THEN 0
    WHEN {_DUCKDB_MAF_FILLED_SQL} THEN s._ploidy * s.allelefrequency_effect
    ELSE NULL
END"""

# Every resolved dose goes through the row's formula (#23); the engine and
# ``contributions`` share these, so both score dominant / recessive rows alike.
_DUCKDB_RESOLVED_DOSAGE_PRESENT_ONLY = _with_formula_sql(_DUCKDB_RESOLVED_DOSAGE_PRESENT_ONLY)
_DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY = _with_formula_sql(_DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY)
_DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY_STRICT = _with_formula_sql(_DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY_STRICT)
_DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY_MAF = _with_formula_sql(
    _DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY_MAF,
    _DUCKDB_MAF_FILLED_SQL,
)

# The dose the reference curve would give this person for the row (#24). It replaces only a
# dose read from a genotype or a REF: a missing one stays missing, an expected one expected.
_DUCKDB_PANEL_DOSAGE = f"""\
CASE
    WHEN s.resolved_dosage IS NULL OR s.variants_maf_filled = 1 OR s.panel_copies IS NULL THEN s.resolved_dosage
    ELSE ({_with_formula_sql(
        "CASE WHEN s.effect_allele = s._panel_ref THEN greatest(s._ploidy - s.panel_copies, 0) ELSE s.panel_copies END"
    )}) * s._dose_scale
END"""

_DUCKDB_WEIGHTED_DOSAGE_ADDITIVE = f"""\
s.effect_weight * resolved_dosage"""

_DUCKDB_WEIGHTED_DOSAGE_GENOBOOST = """\
CASE resolved_dosage
    WHEN 0 THEN s.dosage_0_weight
    WHEN 1 THEN s.dosage_1_weight
    WHEN 2 THEN s.dosage_2_weight
    ELSE 0.0
END"""


_DEFAULT_DUCKDB_MEMORY_PERCENT = 75


def _resolve_duckdb_memory_limit() -> str:
    """Compute DuckDB per-connection memory limit.

    Resolution order:
      1. ``PRS_DUCKDB_MEMORY_LIMIT`` env var (e.g. ``"8GB"``) — used as-is.
      2. ``PRS_DUCKDB_MEMORY_PERCENT`` env var — percentage of total RAM.
      3. Default: 75% of total RAM.
    """
    import os

    import psutil

    explicit = os.environ.get("PRS_DUCKDB_MEMORY_LIMIT", "").strip()
    if explicit:
        return explicit

    total_bytes = psutil.virtual_memory().total
    pct_str = os.environ.get("PRS_DUCKDB_MEMORY_PERCENT", "").strip()
    pct = int(pct_str) if pct_str else _DEFAULT_DUCKDB_MEMORY_PERCENT
    limit_bytes = int(total_bytes * pct / 100)
    limit_gb = max(limit_bytes / (1024**3), 1.0)
    return f"{limit_gb:.1f}GB"


@dataclass
class _DuckDbScoreAgg:
    """Additive per-chunk totals from the DuckDB scoring join."""

    prs_score: float = 0.0
    observed_called: int = 0
    variants_observed: int = 0
    variants_assumed_hom_ref: int = 0
    variants_unscorable_absent: int = 0
    variants_no_call: int = 0
    variants_allele_mismatch: int = 0
    variants_maf_filled: int = 0
    variants_ref_resolved_panel: int = 0
    variants_ref_resolved_fasta: int = 0
    weight_mass_matched: float = 0.0
    variants_ploidy_conflict: int = 0
    variants_hemizygous: int = 0
    variants_counted_once: int = 0
    variants_callable_reference: int = 0
    panel_score: float = 0.0
    variants_outside_panel: int = 0
    weight_mass_outside_panel: float = 0.0
    rows_reread: int = 0
    matched_terms: _MatchedTermSums | None = None

    def add(self, other: _DuckDbScoreAgg) -> None:
        self.prs_score += other.prs_score
        self.panel_score += other.panel_score
        self.variants_outside_panel += other.variants_outside_panel
        self.weight_mass_outside_panel += other.weight_mass_outside_panel
        self.rows_reread += other.rows_reread
        self.observed_called += other.observed_called
        self.variants_observed += other.variants_observed
        self.variants_assumed_hom_ref += other.variants_assumed_hom_ref
        self.variants_unscorable_absent += other.variants_unscorable_absent
        self.variants_no_call += other.variants_no_call
        self.variants_allele_mismatch += other.variants_allele_mismatch
        self.variants_maf_filled += other.variants_maf_filled
        self.variants_ref_resolved_panel += other.variants_ref_resolved_panel
        self.variants_ref_resolved_fasta += other.variants_ref_resolved_fasta
        self.weight_mass_matched += other.weight_mass_matched
        self.variants_ploidy_conflict += other.variants_ploidy_conflict
        self.variants_hemizygous += other.variants_hemizygous
        self.variants_counted_once += other.variants_counted_once
        self.variants_callable_reference += other.variants_callable_reference
        if other.matched_terms is not None:
            if self.matched_terms is None:
                self.matched_terms = _MatchedTermSums()
            self.matched_terms.add(other.matched_terms)


def _scoring_weight_mass_total(scoring_norm: pl.LazyFrame, *, dosage_weight: bool) -> float:
    if dosage_weight:
        expr = pl.max_horizontal(
            pl.col("dosage_0_weight").abs(),
            pl.col("dosage_1_weight").abs(),
            pl.col("dosage_2_weight").abs(),
        ).sum()
    else:
        expr = pl.col("effect_weight").abs().sum()
    value = scoring_norm.select(expr.alias("mass")).collect().item()
    return float(value or 0.0)


_DUCKDB_SCORING_RELATION = "scoring_resolved"
_DUCKDB_MULTI_ROW_SITES = "_prs_multi_row_sites"


@dataclass(frozen=True)
class _UniverseSql:
    """The REF relations of a universe: one row per place, and one per scoring row (``panel_rows``)."""

    places: str
    rows: str | None = None
    in_scope: str = "TRUE"
    in_par: str = "FALSE"


def _duckdb_universe_sql(
    conn: duckdb.DuckDBPyConnection, universe: ReferenceUniverse
) -> _UniverseSql:
    """SQL for the REF set, read straight from the universe parquet.

    ``read_parquet`` keeps the ~34M-row REF set inside DuckDB, which streams it
    under the connection's ``memory_limit`` and spills to disk if needed — the same
    reason the reference-panel path scans the 75M-row ``.pvar`` instead of loading
    it into polars. A restoration scope is a test of each scoring row against the
    registered position set; scopes are small and bounded (a chip is ~648K positions),
    unlike the universe itself.
    """
    in_scope = "TRUE"
    if universe.scope_frame is not None:
        conn.register("restoration_scope", universe.scope_frame.collect().to_arrow())
        in_scope = (
            "EXISTS (SELECT 1 FROM restoration_scope rs"
            " WHERE rs.chrom = sc.chr_name_norm AND rs.pos = sc.chr_pos_norm)"
        )
    places = (
        "SELECT u.chrom AS _u_chrom, u.pos AS _u_pos, u.ref AS _u_ref, u.ref_source AS _u_src"
        f" FROM read_parquet('{universe.source_path}') u"
    )
    rows = None if universe.panel_rows_path is None else f"read_parquet('{universe.panel_rows_path}')"
    in_par = _in_par_x_sql("sc.chr_name_norm", "sc.chr_pos_norm", universe.genome_build)
    return _UniverseSql(places, rows, in_scope, in_par)


def _duckdb_callable_sql(conn: duckdb.DuckDBPyConnection, positions: pl.LazyFrame | None) -> str:
    """The strict contract's per-row ``_in_callable`` test over alias ``sc``.

    Registers the callable set once per connection as ``callable_scope`` (the caller
    unregisters it: a prepared ``genotype_tables`` connection outlives the call).
    No set is ``FALSE``: strict then scores present calls only.
    """
    if positions is None:
        return "FALSE"
    conn.register(_DUCKDB_CALLABLE_SCOPE, positions.collect().to_arrow())
    return (
        f"EXISTS (SELECT 1 FROM {_DUCKDB_CALLABLE_SCOPE} cs"
        " WHERE cs.chrom = sc.chr_name_norm AND cs.pos = sc.chr_pos_norm)"
    )


def _duckdb_scoring_relation(
    conn: duckdb.DuckDBPyConnection,
    *,
    universe_sql: _UniverseSql | None,
    callable_sql: str | None = None,
    fill: bool = True,
) -> None:
    """Expose the registered ``scoring`` rows as ``scoring_resolved``.

    With restoration on, a null/empty ``reference_allele`` is filled by a SQL LEFT
    JOIN against the universe relation, or against the per-row panel table where the
    place alone has no REF (#24), and ``ref_resolved_source`` records which tier supplied
    it. With restoration off, or ``fill=False`` (a mode where an absent row is never
    hom-ref), the column is a typed null so the scoring SQL can reference it
    unconditionally. ``callable_sql`` (strict contract only, see
    :func:`_duckdb_callable_sql`) adds the per-row ``_in_callable`` flag.

    ``_outside_panel`` marks a row no reference curve counted (#24, point 2): the
    per-row table says the panel did not match it, or the universe took the place's REF
    from elsewhere than the panel and that table does not know the place. The universe's
    source alone does not say it: it reads the panel's PAR1/PAR2 contigs as absent, and a
    place with several REFs as unresolved or FASTA. So a pseudoautosomal place, a
    place neither table knows, and every row without the per-row table stay False.

    ``_panel_ref`` is the REF of the panel record the curve counted the row on (null without
    the per-row table or where neither says), and ``_panel_event`` that record's change, null
    where the row names only its REF; ``_panel_snv`` then says whether that record is an SNV.
    See :func:`_record_events_sql`.
    """
    callable_column = "" if callable_sql is None else f", ({callable_sql}) AS _in_callable"
    if universe_sql is None:
        conn.execute(
            f"CREATE OR REPLACE TEMP VIEW {_DUCKDB_SCORING_RELATION} AS "
            f"SELECT sc.*, CAST(NULL AS VARCHAR) AS ref_resolved_source, FALSE AS _outside_panel,"
            f" CAST(NULL AS VARCHAR) AS _panel_ref, CAST(NULL AS VARCHAR) AS _panel_event,"
            f" sc.effect_is_snv AS _panel_snv{callable_column} FROM scoring sc"
        )
        return
    row_ref, row_join, outside, panel_snv = "CAST(NULL AS VARCHAR)", "", "FALSE", "sc.effect_is_snv"
    panel_ref, panel_alt = "CAST(NULL AS VARCHAR)", "CAST(NULL AS VARCHAR)"
    conn.execute(_DUCKDB_EVENT_MACRO)
    if universe_sql.rows is not None:
        has_other = "other_allele" in conn.execute("SELECT * FROM scoring LIMIT 0").pl().columns
        other = "upper(sc.other_allele)" if has_other else "CAST(NULL AS VARCHAR)"
        row_ref, panel_snv = "r.ref", "COALESCE(r.counted_snv, sc.effect_is_snv)"
        row_join = f"""
        LEFT JOIN {universe_sql.rows} r
          ON r.chrom = sc.chr_name_norm AND r.pos = sc.chr_pos_norm AND r.has_other = sc._has_other
          AND r.effect_allele = upper(sc.effect_allele)
          AND r.other_allele IS NOT DISTINCT FROM {other}
          AND r.other_candidates IS NOT DISTINCT FROM upper(sc.other_candidates)
        LEFT JOIN (
            SELECT DISTINCT k.chrom, k.pos FROM {universe_sql.rows} k
            SEMI JOIN scoring sk ON sk.chr_name_norm = k.chrom AND sk.chr_pos_norm = k.pos
        ) kp ON kp.chrom = sc.chr_name_norm AND kp.pos = sc.chr_pos_norm"""
        not_panel = ", ".join(f"'{name}'" for name in _NOT_A_PANEL_REF)
        outside = (
            f"COALESCE(NOT r.matched, u._u_src IN ({not_panel}) AND NOT {universe_sql.in_par} AND kp.pos IS NULL, FALSE)"
        )
        panel_ref = "CASE WHEN r.matched THEN r.ref WHEN r.matched IS NULL AND u._u_src = 'panel' THEN u._u_ref END"
        named_other = "CASE WHEN sc._has_other THEN NULLIF(sc.other_allele, '') END" if has_other else "CAST(NULL AS VARCHAR)"
        panel_alt = f"CASE WHEN sc.effect_allele = ({panel_ref}) THEN {named_other} ELSE sc.effect_allele END"
    found = f"COALESCE({row_ref}, u._u_ref)"
    fills = f"sc._in_scope AND NULLIF(sc.reference_allele, '') IS NULL AND {found} IS NOT NULL"
    conn.execute(f"""
        CREATE OR REPLACE TEMP VIEW {_DUCKDB_SCORING_RELATION} AS
        SELECT
            sc.* EXCLUDE (reference_allele, _in_scope),
            CASE WHEN {fills} THEN {found} ELSE NULLIF(sc.reference_allele, '') END AS reference_allele,
            CASE WHEN {fills} THEN CASE WHEN {row_ref} IS NOT NULL THEN 'panel' ELSE u._u_src END END
                AS ref_resolved_source,
            {outside} AS _outside_panel,
            {panel_ref} AS _panel_ref,
            prs_event({panel_ref}, {panel_alt}) AS _panel_event,
            {panel_snv} AS _panel_snv{callable_column}
        FROM (SELECT sc.*, ({universe_sql.in_scope if fill else 'FALSE'}) AS _in_scope FROM scoring sc) sc
        LEFT JOIN ({universe_sql.places}) u
          ON u._u_chrom = sc.chr_name_norm AND u._u_pos = sc.chr_pos_norm{row_join}
    """)


def _duckdb_score_registered(
    conn: duckdb.DuckDBPyConnection,
    *,
    join_sql: str,
    resolved_dosage_sql: str,
    counter_sql: str,
    weighted_sql: str,
    variant_mass_sql: str,
    matched_terms: bool = False,
    multi_row_sites: bool = False,
    read_as_panel: bool = False,
) -> _DuckDbScoreAgg:
    matched_sql = ""
    panel_weighted_sql, reread_sql, panel_dosage_sql = weighted_sql, "0", ""
    if read_as_panel:
        panel_dosage_sql = f", panel AS (SELECT s.*, {_DUCKDB_PANEL_DOSAGE} AS panel_dosage FROM resolved s)"
        panel_weighted_sql = weighted_sql.replace("resolved_dosage", "panel_dosage")
        reread_sql = "COUNT(*) FILTER (WHERE NOT s._outside_panel AND panel_dosage IS DISTINCT FROM resolved_dosage)"
    if matched_terms:
        # A frequency-filled row is matched (its expected dose is in the sum) but
        # adds no variance and has no genotype to share a site with.
        matched = (
            "resolved_dosage IS NOT NULL"
            " AND s.effect_weight IS NOT NULL AND s.effect_weight <> 0"
        )
        genotyped = "variants_maf_filled = 0"
        usable = (
            "s.allelefrequency_effect IS NOT NULL"
            " AND s.allelefrequency_effect >= 0 AND s.allelefrequency_effect <= 1"
        )
        shared = (
            f"LIST(s.chr_name_norm || ':' || CAST(s.chr_pos_norm AS VARCHAR)) FILTER (WHERE {matched} AND {genotyped}"
            f" AND EXISTS (SELECT 1 FROM {_DUCKDB_MULTI_ROW_SITES} d"
            " WHERE d.chrom = s.chr_name_norm AND d.pos = s.chr_pos_norm))"
            if multi_row_sites else "CAST([] AS VARCHAR[])"
        )
        # A dominant / recessive term is a Bernoulli dose: P(>= 1 copy) or P(2 copies) (#23).
        bernoulli = (
            f"(CASE WHEN s._formula = {FORMULA_DOMINANT}"
            " THEN 1.0 - (1.0 - s.allelefrequency_effect) * (1.0 - s.allelefrequency_effect)"
            " ELSE s.allelefrequency_effect * s.allelefrequency_effect END)"
        )
        matched_sql = f""",
            COALESCE(SUM(CASE WHEN {matched} AND {usable} AND s._formula = {FORMULA_ADDITIVE}
                THEN s.effect_weight * s._dose_scale * s._ploidy * s.allelefrequency_effect
                WHEN {matched} AND {usable} THEN s.effect_weight * {bernoulli} END), 0.0) AS mt_mean,
            COALESCE(SUM(CASE WHEN {matched} AND {usable} AND {genotyped} AND s._formula = {FORMULA_ADDITIVE}
                THEN s.effect_weight * s.effect_weight * s._dose_scale * s._dose_scale * s._ploidy
                     * s.allelefrequency_effect * (1.0 - s.allelefrequency_effect)
                WHEN {matched} AND {usable} AND {genotyped}
                THEN s.effect_weight * s.effect_weight * {bernoulli} * (1.0 - {bernoulli}) END), 0.0) AS mt_variance,
            COALESCE(SUM(CASE WHEN {matched} AND {usable} THEN 1 ELSE 0 END), 0) AS mt_n_with,
            COALESCE(SUM(CASE WHEN {matched} AND NOT ({usable}) THEN 1 ELSE 0 END), 0) AS mt_n_missing,
            {shared} AS mt_shared"""
    row = conn.execute(f"""
        WITH resolved AS (
            SELECT
                s.*,
                ({resolved_dosage_sql}) * s._dose_scale AS resolved_dosage,
                {variant_mass_sql} AS variant_mass,
                {counter_sql}
            {join_sql}
        ){panel_dosage_sql}
        SELECT
            COALESCE(SUM({weighted_sql}), 0.0) AS prs_score,
            COALESCE(SUM(observed_called), 0) AS observed_called,
            COALESCE(SUM(variants_observed), 0) AS variants_observed,
            COALESCE(SUM(variants_assumed_hom_ref), 0) AS variants_assumed_hom_ref,
            COALESCE(SUM(variants_unscorable_absent), 0) AS variants_unscorable_absent,
            COALESCE(SUM(variants_no_call), 0) AS variants_no_call,
            COALESCE(SUM(variants_allele_mismatch), 0) AS variants_allele_mismatch,
            COALESCE(SUM(variants_maf_filled), 0) AS variants_maf_filled,
            COALESCE(SUM(variants_ref_resolved_panel), 0) AS variants_ref_resolved_panel,
            COALESCE(SUM(variants_ref_resolved_fasta), 0) AS variants_ref_resolved_fasta,
            COALESCE(SUM(CASE WHEN resolved_dosage IS NOT NULL AND variants_maf_filled = 0 THEN variant_mass ELSE 0.0 END), 0.0) AS weight_mass_matched,
            COALESCE(SUM(CASE WHEN s.GT IS NOT NULL AND s.ploidy_conflict THEN 1 ELSE 0 END), 0) AS variants_ploidy_conflict,
            COALESCE(SUM(CASE WHEN resolved_dosage IS NOT NULL AND s._ploidy <> 2 THEN 1 ELSE 0 END), 0) AS variants_hemizygous,
            COALESCE(SUM(CASE WHEN resolved_dosage IS NOT NULL AND s._ploidy <> 2 AND s._dose_scale = 1 THEN 1 ELSE 0 END), 0)
                AS variants_counted_once,
            COALESCE(SUM(variants_callable_reference), 0) AS variants_callable_reference,
            COALESCE(SUM({panel_weighted_sql}) FILTER (WHERE NOT s._outside_panel), 0.0) AS panel_score,
            COUNT(*) FILTER (WHERE s._outside_panel AND resolved_dosage IS NOT NULL) AS variants_outside_panel,
            COALESCE(SUM(variant_mass) FILTER (WHERE s._outside_panel AND resolved_dosage IS NOT NULL), 0.0)
                AS weight_mass_outside_panel,
            {reread_sql} AS rows_reread{matched_sql}
        FROM {"panel" if read_as_panel else "resolved"} s
    """).fetchone()
    assert row is not None
    sums: _MatchedTermSums | None = None
    if matched_terms:
        shared_sites: dict[str, int] = {}
        for site in row[23] or []:
            shared_sites[site] = shared_sites.get(site, 0) + 1
        sums = _MatchedTermSums(
            mean=float(row[19] or 0.0),
            variance=float(row[20] or 0.0),
            n_with_frequency=int(row[21]),
            n_missing_frequency=int(row[22]),
            shared_sites=shared_sites,
        )
    return _DuckDbScoreAgg(
        matched_terms=sums,
        prs_score=float(row[0]),
        observed_called=int(row[1]),
        variants_observed=int(row[2]),
        variants_assumed_hom_ref=int(row[3]),
        variants_unscorable_absent=int(row[4]),
        variants_no_call=int(row[5]),
        variants_allele_mismatch=int(row[6]),
        variants_maf_filled=int(row[7]),
        variants_ref_resolved_panel=int(row[8]),
        variants_ref_resolved_fasta=int(row[9]),
        weight_mass_matched=float(row[10] or 0.0),
        variants_ploidy_conflict=int(row[11]),
        variants_hemizygous=int(row[12]),
        variants_counted_once=int(row[13]),
        variants_callable_reference=int(row[14]),
        panel_score=float(row[15]),
        variants_outside_panel=int(row[16]),
        weight_mass_outside_panel=float(row[17] or 0.0),
        rows_reread=int(row[18]),
    )


def compute_prs_duckdb(
    vcf_path: Path | str,
    scoring_file: Path | pl.LazyFrame | str,
    genome_build: str = "GRCh38",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    pgs_id: str = "unknown",
    trait_reported: str | None = None,
    genotypes_parquet: Path | str | None = None,
    genotypes_lf: pl.LazyFrame | None = None,
    genotype_tables: PreparedGenotypeTables | None = None,
    genotype_table_key: str | None = None,
    memory_limit: str | None = None,
    genotype_input_mode: str | GenotypeInputMode = GenotypeInputMode.AUTO,
    maf_fill: bool = False,
    reference_restoration: RestorationScope = False,
    reference_universe_path: Path | str | None = None,
    reference_universe: ReferenceUniverse | None = None,
    sample_build: str | None = None,
    sample_karyotype: Karyotype | KaryotypeCall | str | None = None,
    x_coding: XChromosomeCoding | str = XChromosomeCoding.COPIES,
    strand_flips: StrandFlips | None = None,
    scoring_contract: ScoringContract | str = ScoringContract.DEFAULT,
) -> PRSResult:
    """Compute a polygenic risk score using DuckDB for the join and aggregation.

    Functionally equivalent to ``compute_prs()`` but uses DuckDB SQL instead of
    polars for the variant-matching join and weighted-sum aggregation. Scoring
    files larger than the join chunk size are joined in bounded chunks (the
    size comes from available RAM, clamped to 250,000-2,000,000 rows, unless
    ``PRS_SCORING_JOIN_CHUNK_SIZE`` sets it; see ``memory.scoring_join_chunk_size``) — the same idea as reference-panel genotype
    chunking — so a 9.5M-variant score cannot native-crash one giant join.
    ``check_memory_pressure`` runs before each chunk.

    Either *genotype_tables* (preferred when scoring many PGS IDs against the
    same genomes — tables stay loaded, only ``scoring`` is replaced),
    *genotypes_parquet* (DuckDB reads the file directly), or *genotypes_lf*
    (materialized to Arrow) must be provided. If none of those is given, the
    VCF is read via polars-bio and materialized to a temporary Arrow table.

    Args:
        vcf_path: Path to VCF file (used only when neither genotypes arg is provided)
        scoring_file: Path to scoring file, PGS ID string, or pre-loaded LazyFrame
        genome_build: Genome build for downloading scoring files
        cache_dir: Cache directory for downloaded scoring files
        pgs_id: PGS ID for result labeling
        trait_reported: Trait name for result labeling
        genotypes_parquet: Path to normalized genotypes parquet (best for DuckDB)
        genotypes_lf: Pre-built genotypes LazyFrame (collected to Arrow for DuckDB)
        genotype_tables: Prepared DuckDB tables (genomes loaded once). When set,
            ``genotype_table_key`` selects which table to join and the connection
            is not closed.
        genotype_table_key: Sample key in ``genotype_tables.tables``.
        memory_limit: DuckDB memory limit (e.g. ``"2GB"``). Falls back to
            ``PRS_DUCKDB_MEMORY_LIMIT`` / ``PRS_DUCKDB_MEMORY_PERCENT`` env vars,
            then 75% of total RAM.
        genotype_input_mode: How absent scoring loci are interpreted:
            ``auto`` (default), ``variant_only``, ``all_sites``, or
            ``plink_present_only``.
        maf_fill: When True and the scoring file has ``allelefrequency_effect``,
            substitute ``dosage = 2 * MAF`` for absent variants that would
            otherwise be unscorable and for places the file has but could not
            read (``./.``). Tracked as ``variants_maf_filled``.
        sample_karyotype: As in :func:`compute_prs`; inferred (cached per
            parquet) when ``None``.
        x_coding: As in :func:`compute_prs`.
        strand_flips: As in :func:`compute_prs`.
        scoring_contract: As in :func:`compute_prs`.

    Returns:
        PRSResult with computed score, match statistics, and optionally
        theoretical distribution stats and percentile.
    """
    contract = check_scoring_contract(
        scoring_contract, maf_fill=maf_fill, reference_restoration=reference_restoration
    )
    strict = contract is ScoringContract.STRICT
    _assert_sample_build_matches(sample_build, genome_build, pgs_id)
    with start_action(
        action_type="prs:compute_duckdb",
        vcf_path=str(vcf_path),
        pgs_id=pgs_id,
        genome_build=genome_build,
    ):
        scoring_lf = _resolve_scoring(scoring_file, genome_build, cache_dir)
        formula = _scoring_formula(scoring_file, scoring_lf, genome_build, cache_dir, pgs_id)
        model_flags = formula.flags
        # Kept apart so a chunk is sliced before the flip join: a slice above that join
        # is not pushed below it, so every chunk would read the file from row 0.
        scoring_base = _normalize_scoring_columns(scoring_lf)
        score_flips = flips_for_score(strand_flips, pgs_id)
        scoring_norm = apply_strand_flips(scoring_base, score_flips)

        # Resolve the genotype input mode up front (cheap — schema + 1-row probe)
        # so reference restoration can be gated on variant_only before the scoring
        # frame is collected. ``geno_mode_lf`` is reused for DuckDB registration
        # below so the VCF/parquet is not read twice. A prepared table session
        # already resolved the mode when the genomes were loaded.
        shared_tables = genotype_tables
        geno_mode_lf: pl.LazyFrame | None = None
        if shared_tables is not None:
            if not genotype_table_key:
                raise ValueError("genotype_table_key is required when genotype_tables is set")
            resolved_mode = shared_tables.mode_for(genotype_table_key)
            requested_mode = _normalize_genotype_input_mode(genotype_input_mode)
            if requested_mode != GenotypeInputMode.AUTO:
                resolved_mode = requested_mode
        elif genotypes_parquet is not None:
            geno_mode_lf = read_genotypes(genotypes_parquet)
            resolved_mode = _resolve_genotype_input_mode(genotype_input_mode, geno_mode_lf)
        elif genotypes_lf is not None:
            geno_mode_lf = _normalize_genotype_columns(genotypes_lf)
            resolved_mode = _resolve_genotype_input_mode(genotype_input_mode, geno_mode_lf)
        else:
            geno_mode_lf = read_genotypes(vcf_path)
            resolved_mode = _resolve_genotype_input_mode(genotype_input_mode, geno_mode_lf)

        # Resolve the REF universe handle (it fills a REF in variant_only mode only; in
        # every mode it says which rows the reference curves counted). The fill itself happens in SQL against the universe parquet — see
        # ``_duckdb_scoring_relation``, which also supplies the ``ref_resolved_source``
        # column (typed null when restoration is off) that the scoring SQL reads.
        ref_universe = _resolve_reference_universe(
            reference_universe=reference_universe,
            reference_universe_path=reference_universe_path,
            reference_restoration=reference_restoration,
            resolved_mode=resolved_mode,
            genome_build=genome_build,
            cache_dir=cache_dir,
            any_mode=True,
        )

        if shared_tables is not None:
            karyotype = resolve_karyotype(
                sample_karyotype,
                genotypes_parquet=shared_tables.paths.get(str(genotype_table_key)),
                genome_build=genome_build,
            )
        else:
            karyotype = resolve_karyotype(
                sample_karyotype,
                genotypes_lf=genotypes_lf,
                genotypes_parquet=genotypes_parquet if genotypes_parquet is not None else (
                    vcf_path if genotypes_lf is None else None
                ),
                genome_build=genome_build,
            )
        scoring_norm = _add_ploidy_columns(scoring_norm, karyotype, genome_build, x_coding)

        from just_prs.memory import check_memory_pressure, scoring_join_chunk_size

        schema_names = scoring_norm.collect_schema().names()
        variants_total, variants_strand_flipped = _count_rows_and_flips(scoring_norm)
        check_memory_pressure(pgs_id)

        dosage_weight = DOSAGE_WEIGHT_COLUMNS[0] in schema_names
        weighted_sql = _DUCKDB_WEIGHTED_DOSAGE_GENOBOOST if dosage_weight else _DUCKDB_WEIGHTED_DOSAGE_ADDITIVE
        if dosage_weight:
            variant_mass_sql = "greatest(abs(s.dosage_0_weight), abs(s.dosage_1_weight), abs(s.dosage_2_weight))"
        else:
            variant_mass_sql = "abs(s.effect_weight)"

        weight_mass_total = _scoring_weight_mass_total(scoring_norm, dosage_weight=dosage_weight)
        chunk_size = scoring_join_chunk_size(variants_total)
        chunked = variants_total > chunk_size > 0

        mem_limit = memory_limit or (
            shared_tables.memory_limit if shared_tables is not None else _resolve_duckdb_memory_limit()
        )
        own_conn = shared_tables is None
        if shared_tables is not None:
            conn = shared_tables.conn
            geno_from = shared_tables.table_name(str(genotype_table_key))
        else:
            conn = duckdb.connect(config={"memory_limit": mem_limit})
            conn.execute("SET arrow_large_buffer_size = true")
            if genotypes_parquet is not None:
                geno_from = f"read_parquet('{_sql_literal_path(Path(genotypes_parquet))}')"
            else:
                assert geno_mode_lf is not None
                conn.register("genotypes_tbl", geno_mode_lf.collect().to_arrow())
                geno_from = "genotypes_tbl"
        registered_callable = False
        registered_sites = False
        try:

            has_maf_col_ddb = "allelefrequency_effect" in schema_names
            do_maf_fill_ddb = maf_fill and has_maf_col_ddb and not dosage_weight

            universe_sql = (
                _duckdb_universe_sql(conn, ref_universe) if ref_universe is not None else None
            )
            callable_sql = (
                _duckdb_callable_sql(conn, _callable_positions(reference_restoration)) if strict else None
            )
            registered_callable = callable_sql not in (None, "FALSE")
            read_as_panel = ref_universe is not None and ref_universe.panel_rows_path is not None

            if resolved_mode == GenotypeInputMode.VARIANT_ONLY and strict:
                join_sql = _duckdb_matched_sql(geno_from, keep_absent=True, read_as_panel=read_as_panel)
                resolved_dosage_sql = _DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY_STRICT
                callable_reference = _DUCKDB_STRICT_CALLABLE_REFERENCE_SQL
                counter_sql = f"""
                    (CASE WHEN s.GT IS NOT NULL THEN 1 ELSE 0 END) AS variants_observed,
                    (CASE WHEN s.GT IS NOT NULL AND NOT ({_DUCKDB_NO_CALL_SQL}) THEN 1 ELSE 0 END) AS observed_called,
                    0 AS variants_assumed_hom_ref,
                    (CASE WHEN s.GT IS NULL AND NOT {callable_reference} THEN 1 ELSE 0 END) AS variants_unscorable_absent,
                    (CASE WHEN s.GT IS NOT NULL AND {_DUCKDB_NO_CALL_SQL} THEN 1 ELSE 0 END) AS variants_no_call,
                    (CASE WHEN s.allele_mismatch THEN 1 ELSE 0 END) AS variants_allele_mismatch,
                    0 AS variants_maf_filled,
                    (CASE WHEN {callable_reference} AND s.ref_resolved_source = 'panel' THEN 1 ELSE 0 END) AS variants_ref_resolved_panel,
                    (CASE WHEN {callable_reference} AND s.ref_resolved_source = 'fasta' THEN 1 ELSE 0 END) AS variants_ref_resolved_fasta,
                    (CASE WHEN {callable_reference} THEN 1 ELSE 0 END) AS variants_callable_reference
                """
            elif resolved_mode == GenotypeInputMode.VARIANT_ONLY:
                join_sql = _duckdb_matched_sql(geno_from, keep_absent=True, read_as_panel=read_as_panel)
                if do_maf_fill_ddb:
                    resolved_dosage_sql = _DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY_MAF
                    counter_sql = f"""
                        (CASE WHEN s.GT IS NOT NULL THEN 1 ELSE 0 END) AS variants_observed,
                        (CASE WHEN s.GT IS NOT NULL AND NOT ({_DUCKDB_NO_CALL_SQL}) THEN 1 ELSE 0 END) AS observed_called,
                        (CASE WHEN s.GT IS NULL AND {_DUCKDB_REFERENCE_KNOWN_SQL} THEN 1 ELSE 0 END) AS variants_assumed_hom_ref,
                        (CASE WHEN s.GT IS NULL AND NOT ({_DUCKDB_REFERENCE_KNOWN_SQL}) AND NOT ({_DUCKDB_MAF_AVAILABLE_SQL}) THEN 1 ELSE 0 END) AS variants_unscorable_absent,
                        (CASE WHEN s.GT IS NOT NULL AND {_DUCKDB_NO_CALL_SQL} THEN 1 ELSE 0 END) AS variants_no_call,
                        (CASE WHEN s.allele_mismatch THEN 1 ELSE 0 END) AS variants_allele_mismatch,
                        (CASE WHEN {_DUCKDB_MAF_FILLED_SQL} THEN 1 ELSE 0 END) AS variants_maf_filled,
                        (CASE WHEN s.GT IS NULL AND s.ref_resolved_source = 'panel' THEN 1 ELSE 0 END) AS variants_ref_resolved_panel,
                        (CASE WHEN s.GT IS NULL AND s.ref_resolved_source = 'fasta' THEN 1 ELSE 0 END) AS variants_ref_resolved_fasta,
                        0 AS variants_callable_reference
                    """
                else:
                    resolved_dosage_sql = _DUCKDB_RESOLVED_DOSAGE_VARIANT_ONLY
                    counter_sql = f"""
                        (CASE WHEN s.GT IS NOT NULL THEN 1 ELSE 0 END) AS variants_observed,
                        (CASE WHEN s.GT IS NOT NULL AND NOT ({_DUCKDB_NO_CALL_SQL}) THEN 1 ELSE 0 END) AS observed_called,
                        (CASE WHEN s.GT IS NULL AND {_DUCKDB_REFERENCE_KNOWN_SQL} THEN 1 ELSE 0 END) AS variants_assumed_hom_ref,
                        (CASE WHEN s.GT IS NULL AND NOT ({_DUCKDB_REFERENCE_KNOWN_SQL}) THEN 1 ELSE 0 END) AS variants_unscorable_absent,
                        (CASE WHEN s.GT IS NOT NULL AND {_DUCKDB_NO_CALL_SQL} THEN 1 ELSE 0 END) AS variants_no_call,
                        (CASE WHEN s.allele_mismatch THEN 1 ELSE 0 END) AS variants_allele_mismatch,
                        0 AS variants_maf_filled,
                        (CASE WHEN s.GT IS NULL AND s.ref_resolved_source = 'panel' THEN 1 ELSE 0 END) AS variants_ref_resolved_panel,
                        (CASE WHEN s.GT IS NULL AND s.ref_resolved_source = 'fasta' THEN 1 ELSE 0 END) AS variants_ref_resolved_fasta,
                        0 AS variants_callable_reference
                    """
            else:
                join_sql = _duckdb_matched_sql(geno_from, keep_absent=False, read_as_panel=read_as_panel)
                resolved_dosage_sql = _DUCKDB_RESOLVED_DOSAGE_PRESENT_ONLY
                counter_sql = f"""
                    (CASE WHEN s.GT IS NOT NULL THEN 1 ELSE 0 END) AS variants_observed,
                    (CASE WHEN s.GT IS NOT NULL AND NOT ({_DUCKDB_NO_CALL_SQL}) THEN 1 ELSE 0 END) AS observed_called,
                    0 AS variants_assumed_hom_ref,
                    0 AS variants_unscorable_absent,
                    (CASE WHEN s.GT IS NOT NULL AND {_DUCKDB_NO_CALL_SQL} THEN 1 ELSE 0 END) AS variants_no_call,
                    (CASE WHEN s.allele_mismatch THEN 1 ELSE 0 END) AS variants_allele_mismatch,
                    0 AS variants_maf_filled,
                    0 AS variants_ref_resolved_panel,
                    0 AS variants_ref_resolved_fasta,
                    0 AS variants_callable_reference
                """

            # A4/B4: sum the theoretical statistics over the matched terms.
            matched_terms = has_maf_col_ddb and not dosage_weight
            multi_row_sites = False
            if matched_terms:
                sites = _multi_row_sites(scoring_norm)
                if sites.height:
                    conn.register(_DUCKDB_MULTI_ROW_SITES, sites.to_arrow())
                    registered_sites = multi_row_sites = True
            score_kwargs = {
                "join_sql": join_sql,
                "resolved_dosage_sql": resolved_dosage_sql,
                "counter_sql": counter_sql,
                "weighted_sql": weighted_sql,
                "variant_mass_sql": variant_mass_sql,
                "matched_terms": matched_terms,
                "multi_row_sites": multi_row_sites,
                "read_as_panel": read_as_panel,
            }
            fill_refs = resolved_mode == GenotypeInputMode.VARIANT_ONLY
            agg = _DuckDbScoreAgg()
            if variants_total == 0:
                pass
            elif not chunked:
                scoring_df = scoring_norm.collect()
                conn.register("scoring", scoring_df.to_arrow())
                _duckdb_scoring_relation(conn, universe_sql=universe_sql, callable_sql=callable_sql, fill=fill_refs)
                agg = _duckdb_score_registered(conn, **score_kwargs)
                del scoring_df
            else:
                log_message(
                    message_type="prs:duckdb_scoring_chunked",
                    pgs_id=pgs_id,
                    variants_total=variants_total,
                    chunk_size=chunk_size,
                )
                offset = 0
                while offset < variants_total:
                    check_memory_pressure(pgs_id)
                    take = min(chunk_size, variants_total - offset)
                    chunk_df = _add_ploidy_columns(
                        apply_strand_flips(scoring_base.slice(offset, take), score_flips),
                        karyotype, genome_build, x_coding,
                    ).collect()
                    conn.register("scoring", chunk_df.to_arrow())
                    _duckdb_scoring_relation(conn, universe_sql=universe_sql, callable_sql=callable_sql, fill=fill_refs)
                    agg.add(_duckdb_score_registered(conn, **score_kwargs))
                    conn.unregister("scoring")
                    del chunk_df
                    gc.collect()
                    offset += take
        finally:
            if own_conn:
                conn.close()
            else:
                if registered_callable:
                    conn.unregister(_DUCKDB_CALLABLE_SCOPE)
                if registered_sites:
                    conn.unregister(_DUCKDB_MULTI_ROW_SITES)

        prs_score = agg.prs_score
        observed_called = agg.observed_called
        variants_observed = agg.variants_observed
        variants_assumed_hom_ref = agg.variants_assumed_hom_ref
        variants_unscorable_absent = agg.variants_unscorable_absent
        variants_no_call = agg.variants_no_call
        variants_allele_mismatch = agg.variants_allele_mismatch
        variants_ploidy_conflict = agg.variants_ploidy_conflict
        variants_hemizygous = agg.variants_hemizygous
        variants_counted_once = agg.variants_counted_once
        variants_maf_filled = agg.variants_maf_filled
        variants_ref_resolved_panel = agg.variants_ref_resolved_panel
        variants_ref_resolved_fasta = agg.variants_ref_resolved_fasta
        weight_mass_matched = agg.weight_mass_matched
        panel_fields = _panel_score_fields(
            ref_universe, prs_score, agg.panel_score, agg.variants_outside_panel, agg.weight_mass_outside_panel,
            agg.rows_reread,
        )
        variants_callable_reference = agg.variants_callable_reference
        variants_matched = (
            observed_called + variants_assumed_hom_ref + variants_maf_filled + variants_callable_reference
        )

        theoretical_mean: float | None = None
        theoretical_std: float | None = None
        percentile: float | None = None
        percentile_method: str | None = None
        z_score: float | None = None
        reference_mean: float | None = None
        reference_std: float | None = None
        theoretical_basis: str | None = None
        # Both contracts (A4, B4): the statistics cover exactly the terms the sum covers.
        has_freqs = has_maf_col_ddb
        matched_stats = _matched_terms_statistics(
            agg.matched_terms if matched_terms else None,
            pgs_id=pgs_id, dosage_weight=dosage_weight,
            approximated_strict=strict and formula.status == FormulaStatus.APPROXIMATED,
            has_frequency_column=has_maf_col_ddb,
        )
        if matched_stats is not None:
            theoretical_mean, theoretical_std = matched_stats
            theoretical_basis = MATCHED_TERMS_BASIS
        weight_mass_coverage = (
            # Two float sums over the same rows can differ in the last digit.
            min(weight_mass_matched / weight_mass_total, 1.0) if weight_mass_total > 0 else None
        )
        if has_freqs and theoretical_mean is not None and theoretical_std is not None:
            if theoretical_std > 0:
                z = (prs_score - theoretical_mean) / theoretical_std
                percentile = round(_norm_cdf(z) * 100.0, 2)
                percentile_method = MATCHED_TERMS_PERCENTILE_METHOD if strict else "theoretical"
                z_score = z
                reference_mean = theoretical_mean
                reference_std = theoretical_std
            log_message(
                message_type="prs:theoretical_stats",
                pgs_id=pgs_id,
                variants_total=variants_total,
                theoretical_mean=theoretical_mean,
                theoretical_std=theoretical_std,
                percentile=percentile,
            )

        match_rate = variants_matched / variants_total if variants_total > 0 else 0.0

        detected_build, build_mismatch = _detect_build_mismatch(vcf_path, genome_build)

        return PRSResult(
            pgs_id=pgs_id,
            score=prs_score,
            variants_matched=variants_matched,
            variants_total=variants_total,
            match_rate=match_rate,
            variants_observed=variants_observed,
            variants_assumed_hom_ref=variants_assumed_hom_ref,
            variants_unscorable_absent=variants_unscorable_absent,
            variants_no_call=variants_no_call,
            variants_allele_mismatch=variants_allele_mismatch,
            variants_ploidy_conflict=variants_ploidy_conflict,
            variants_maf_filled=variants_maf_filled,
            variants_callable_reference=variants_callable_reference,
            variants_ref_resolved_panel=variants_ref_resolved_panel,
            variants_ref_resolved_fasta=variants_ref_resolved_fasta,
            variants_strand_flipped=variants_strand_flipped,
            weight_mass_matched=weight_mass_matched,
            weight_mass_total=weight_mass_total,
            weight_mass_coverage=weight_mass_coverage,
            **panel_fields,
            genotype_input_mode=resolved_mode.value,
            scoring_contract=contract.value,
            detected_genome_build=detected_build,
            build_mismatch=build_mismatch,
            trait_reported=trait_reported,
            has_allele_frequencies=has_freqs,
            theoretical_basis=theoretical_basis,
            model_flags=model_flags,
            formula_status=formula.status.value,
            formula_unsupported_terms=formula.unsupported_terms,
            formula_terms_modelled=formula.modelled_terms,
            **_karyotype_result_fields(karyotype, x_coding, variants_hemizygous, variants_counted_once),
            theoretical_mean=theoretical_mean,
            theoretical_std=theoretical_std,
            percentile=percentile,
            percentile_method=percentile_method,
            z_score=z_score,
            reference_mean=reference_mean,
            reference_std=reference_std,
        )


_CORRUPT_PARQUET_MARKERS = (
    "out of specification",
    "invalid thrift",
    "metadata size",
    "footer",
    "not a parquet",
)


def _is_corrupt_parquet_error(exc: BaseException) -> bool:
    """Check if an exception looks like a corrupt parquet read."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _CORRUPT_PARQUET_MARKERS)


def _remove_scoring_parquet_cache(
    pgs_id: str, cache_dir: Path, genome_build: str,
) -> bool:
    """Delete a corrupt scoring parquet cache file. Returns True if deleted."""
    from just_prs.scoring import scoring_mirror_dir, scoring_parquet_path

    removed = False
    for folder in (cache_dir, scoring_mirror_dir(cache_dir)):
        parquet = scoring_parquet_path(pgs_id, folder, genome_build)
        if parquet.exists():
            try:
                parquet.unlink()
                removed = True
            except OSError:
                pass
    return removed


def compute_prs_batch(
    vcf_path: Path | str,
    pgs_ids: list[str],
    genome_build: str = "GRCh38",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    genotype_input_mode: str | GenotypeInputMode = GenotypeInputMode.AUTO,
    engine: PRSEngine | str = PRSEngine.DUCKDB,
    genotypes_lf: pl.LazyFrame | None = None,
    memory_limit: str | None = None,
    reference_restoration: RestorationScope = False,
    reference_universe_path: Path | str | None = None,
    reference_universe: ReferenceUniverse | None = None,
    sample_build: str | None = None,
    sample_karyotype: Karyotype | KaryotypeCall | str | None = None,
    x_coding: XChromosomeCoding | str = XChromosomeCoding.COPIES,
    strand_flips: StrandFlips | None = None,
    scoring_contract: ScoringContract | str = ScoringContract.DEFAULT,
) -> "PRSBatchResult":
    """Compute multiple PRS scores for a single VCF file.

    Memory-safe: uses DuckDB engine by default (spill-to-disk), runs
    ``gc.collect()`` after each score, continues on per-score errors
    instead of crashing, and auto-retries once on corrupt parquet caches.

    When reference restoration is requested and no ``reference_universe`` handle
    is injected, the universe is parsed **once** here (from
    ``reference_universe_path``) and reused for every score, so the ~34M-row
    universe is never re-parsed per score.

    Args:
        vcf_path: Path to VCF file
        pgs_ids: List of PGS Catalog score IDs
        genome_build: Genome build
        cache_dir: Cache directory for downloaded scoring files
        genotype_input_mode: How absent scoring loci are interpreted.
        engine: Computation engine — DUCKDB (default, spill-to-disk)
            or POLARS (in-memory).
        genotypes_lf: Pre-built genotypes LazyFrame. When provided,
            vcf_path is not re-read on each iteration.
        memory_limit: DuckDB per-connection memory limit (e.g. "4GB").
            Only used when engine is DUCKDB. Defaults to env var or
            75% of RAM.
        strand_flips: The strand-flip table, applied per score (see :func:`compute_prs`).
        scoring_contract: As in :func:`compute_prs`; validated once, before any score.

    Returns:
        PRSBatchResult with successful results and per-ID outcome tracking.
    """
    import gc

    from just_prs.catalog import PGSCatalogClient
    from just_prs.models import PRSBatchOutcome, PRSBatchResult

    if isinstance(engine, str):
        engine = PRSEngine(engine)

    # Refused up front, before anything is fetched: inside the loop a ValueError
    # would be recorded as a per-score failure.
    check_scoring_contract(scoring_contract, reference_restoration=reference_restoration)
    # All scores share one sample/scoring build — guard once up front.
    _assert_sample_build_matches(sample_build, genome_build, "batch")

    # Resolve the reference-allele universe once for the whole batch (it is
    # catalog-wide and identical for every score). An injected handle wins;
    # otherwise parse it once from the path so each per-score compute reuses the
    # in-memory table instead of re-parsing 34M rows.
    if reference_universe is None and reference_restoration is not False and reference_universe_path is not None:
        scope = _normalize_restoration_scope(reference_restoration, cache_dir, genome_build)
        if scope is not False:
            sub = scope if isinstance(scope, pl.LazyFrame) else None
            reference_universe = prepare_reference_universe(
                reference_universe_path, genome_build=genome_build, scope=sub
            )

    with start_action(
        action_type="prs:compute_batch",
        vcf_path=str(vcf_path),
        pgs_ids=pgs_ids,
        genome_build=genome_build,
        engine=engine.value,
    ):
        results: list[PRSResult] = []
        outcomes: list[PRSBatchOutcome] = []
        failed_ids: list[str] = []
        genotype_tables: PreparedGenotypeTables | None = None
        table_key: str | None = None
        parquet_path = Path(str(vcf_path))
        # The karyotype is a property of the sample: inferred once for the batch.
        if parquet_path.suffix == ".parquet" and parquet_path.is_file() and genotypes_lf is None:
            karyotype = resolve_karyotype(sample_karyotype, genotypes_parquet=parquet_path, genome_build=genome_build)
        else:
            karyotype = resolve_karyotype(
                sample_karyotype,
                genotypes_lf=genotypes_lf,
                genotypes_parquet=vcf_path if genotypes_lf is None else None,
                genome_build=genome_build,
            )
        try:
            if (
                engine == PRSEngine.DUCKDB
                and genotypes_lf is None
                and parquet_path.suffix == ".parquet"
                and parquet_path.is_file()
            ):
                genotype_tables = prepare_genotype_tables(
                    {"sample": parquet_path},
                    memory_limit=memory_limit,
                    genotype_input_mode=genotype_input_mode,
                )
                table_key = "sample"

            with PGSCatalogClient() as client:
                for pgs_id in pgs_ids:
                    attempts = 1
                    try:
                        score_info = client.get_score(pgs_id)
                        trait = score_info.trait_reported

                        if engine == PRSEngine.DUCKDB:
                            result = compute_prs_duckdb(
                                vcf_path=vcf_path,
                                scoring_file=pgs_id,
                                genome_build=genome_build,
                                cache_dir=cache_dir,
                                pgs_id=pgs_id,
                                trait_reported=trait,
                                genotypes_parquet=str(vcf_path) if (genotypes_lf is None and str(vcf_path).endswith(".parquet")) else None,
                                genotypes_lf=genotypes_lf,
                                genotype_tables=genotype_tables,
                                genotype_table_key=table_key,
                                memory_limit=memory_limit,
                                genotype_input_mode=genotype_input_mode,
                                reference_restoration=reference_restoration,
                                reference_universe_path=reference_universe_path,
                                reference_universe=reference_universe,
                                sample_karyotype=karyotype,
                                x_coding=x_coding,
                                strand_flips=strand_flips,
                                scoring_contract=scoring_contract,
                            )
                        else:
                            result = compute_prs(
                                vcf_path=vcf_path,
                                scoring_file=pgs_id,
                                genome_build=genome_build,
                                cache_dir=cache_dir,
                                pgs_id=pgs_id,
                                trait_reported=trait,
                                genotypes_lf=genotypes_lf,
                                genotype_input_mode=genotype_input_mode,
                                reference_restoration=reference_restoration,
                                reference_universe_path=reference_universe_path,
                                reference_universe=reference_universe,
                                sample_karyotype=karyotype,
                                x_coding=x_coding,
                                strand_flips=strand_flips,
                                scoring_contract=scoring_contract,
                            )

                        results.append(result)
                        outcomes.append(PRSBatchOutcome(
                            pgs_id=pgs_id, status="ok", attempts=attempts,
                        ))

                    except Exception as exc:
                        if _is_corrupt_parquet_error(exc):
                            removed = _remove_scoring_parquet_cache(
                                pgs_id, cache_dir, genome_build,
                            )
                            if removed:
                                attempts = 2
                                try:
                                    log_message(
                                        message_type="prs:batch_cache_repair",
                                        pgs_id=pgs_id,
                                    )
                                    score_info = client.get_score(pgs_id)
                                    trait = score_info.trait_reported
                                    if engine == PRSEngine.DUCKDB:
                                        result = compute_prs_duckdb(
                                            vcf_path=vcf_path,
                                            scoring_file=pgs_id,
                                            genome_build=genome_build,
                                            cache_dir=cache_dir,
                                            pgs_id=pgs_id,
                                            trait_reported=trait,
                                            genotypes_parquet=str(vcf_path) if (genotypes_lf is None and str(vcf_path).endswith(".parquet")) else None,
                                            genotypes_lf=genotypes_lf,
                                            genotype_tables=genotype_tables,
                                            genotype_table_key=table_key,
                                            memory_limit=memory_limit,
                                            genotype_input_mode=genotype_input_mode,
                                            reference_restoration=reference_restoration,
                                            reference_universe_path=reference_universe_path,
                                            reference_universe=reference_universe,
                                            sample_karyotype=karyotype,
                                            x_coding=x_coding,
                                            strand_flips=strand_flips,
                                            scoring_contract=scoring_contract,
                                        )
                                    else:
                                        result = compute_prs(
                                            vcf_path=vcf_path,
                                            scoring_file=pgs_id,
                                            genome_build=genome_build,
                                            cache_dir=cache_dir,
                                            pgs_id=pgs_id,
                                            trait_reported=trait,
                                            genotypes_lf=genotypes_lf,
                                            genotype_input_mode=genotype_input_mode,
                                            reference_restoration=reference_restoration,
                                            reference_universe_path=reference_universe_path,
                                            reference_universe=reference_universe,
                                            sample_karyotype=karyotype,
                                            x_coding=x_coding,
                                            strand_flips=strand_flips,
                                            scoring_contract=scoring_contract,
                                        )
                                    results.append(result)
                                    outcomes.append(PRSBatchOutcome(
                                        pgs_id=pgs_id, status="cache_repaired",
                                        attempts=attempts,
                                    ))
                                    gc.collect()
                                    continue
                                except Exception as retry_exc:
                                    log_message(
                                        message_type="prs:batch_retry_failed",
                                        pgs_id=pgs_id,
                                        error=str(retry_exc),
                                    )
                                    failed_ids.append(pgs_id)
                                    outcomes.append(PRSBatchOutcome(
                                        pgs_id=pgs_id, status="failed",
                                        error=str(retry_exc), attempts=attempts,
                                    ))
                                    gc.collect()
                                    continue

                        log_message(
                            message_type="prs:batch_score_failed",
                            pgs_id=pgs_id,
                            error=str(exc),
                        )
                        failed_ids.append(pgs_id)
                        outcomes.append(PRSBatchOutcome(
                            pgs_id=pgs_id, status="failed",
                            error=str(exc), attempts=attempts,
                        ))

                    gc.collect()

            return PRSBatchResult(
                results=results,
                outcomes=outcomes,
                n_total=len(pgs_ids),
                n_ok=len(results),
                n_failed=len(failed_ids),
                failed_ids=failed_ids,
            )
        finally:
            if genotype_tables is not None:
                genotype_tables.close()
