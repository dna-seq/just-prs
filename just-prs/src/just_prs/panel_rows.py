"""How the reference panel reads a scoring row, where its position alone does not say (#24).

The reference-allele universe holds one REF per place, so a place whose panel records
have several REFs (an indel beside another record) has none, and it says nothing about a
row whose alleles the panel does not hold. The curves are summed per scoring row from the
record ``reference._count_rows_once`` picks. This table carries that record's REF, and
whether the panel matched the row at all, for exactly those rows:

- the place has several REFs and a record matches the row: ``ref``, ``matched`` True;
- the panel has the place and no record matches the row: ``ref`` null, ``matched`` False;
- the row names only the REF it counts (``has_other`` false) and the panel record is of the
  other kind (SNV or not) than the row's letters say: ``counted_snv`` tells which. The curve
  took an insertion record for a base whose place has no SNV record, and a reader who took
  the row for an SNV gave a person with the insertion a copy too many.

``counted_snv`` is given on every listed row that names only its REF, and null elsewhere.
Every other row is told by its place: matched, with the universe's REF, where the panel is
the source, and unmatched where the panel lacks the place. The key is the row after strand
flips (``strand.apply_strand_flips``), without a PGS ID: the panel reads the same alleles at
the same place alike in every score. ``has_other`` says whether the file has an ``other_allele``
column: with one, an empty cell matches no record; without one, any record holding the effect
allele does.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path

import duckdb
import polars as pl
from pydantic import BaseModel, Field

from just_prs.strand import PANEL_CHROM_SQL, flip_case_sql, register_macros, site_bits_sql

PANEL_ROW_KEY = ("chrom", "pos", "effect_allele", "other_allele", "other_candidates", "has_other")
PANEL_ROW_COLUMNS = (*PANEL_ROW_KEY, "ref", "matched", "counted_snv")
_MAX_ALLELE_LEN = 1000  # reference._ResolvedRefPanel.match_scoring drops longer alleles


def panel_rows_filename(genome_build: str = "GRCh38") -> str:
    """Build-aware filename: GRCh38 unsuffixed, others ``_<build>``, as the universe's."""
    return "panel_rows.parquet" if genome_build == "GRCh38" else f"panel_rows_{genome_build}.parquet"


class PanelRowBuildStats(BaseModel):
    """What ``build_panel_row_table`` did, for the pipeline's output metadata."""

    genome_build: str
    out_path: str
    n_files: int = 0
    n_ok: int = 0
    n_failed: int = 0
    n_skipped: int = 0
    n_keys: int = 0
    n_with_ref: int = 0
    n_unmatched: int = 0
    n_other_kind: int = 0
    failed_ids: list[str] = Field(default_factory=list)


def _file_shape(path: Path) -> tuple[bool, bool, bool] | None:
    """``(harmonized position, other_allele column, hm_inferOtherAllele column)``; None: nothing to match."""
    names = set(pl.scan_parquet(path).collect_schema().names())
    harmonized = {"hm_chr", "hm_pos"} <= names
    if "effect_allele" not in names or not (harmonized or {"chr_name", "chr_position"} <= names):
        return None
    return harmonized, "other_allele" in names, "hm_inferOtherAllele" in names


def _sql_files(paths: list[Path]) -> str:
    files = ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths)
    return f"read_parquet([{files}], union_by_name = true)"


def _contigs_sql(paths: list[Path], shape: tuple[bool, bool, bool]) -> str:
    column = "hm_chr" if shape[0] else "chr_name"
    return f"SELECT DISTINCT regexp_replace(CAST({column} AS VARCHAR), '^chr', '', 'i') FROM {_sql_files(paths)}"


def _keys_sql(paths: list[Path], shape: tuple[bool, bool, bool], chrom: str) -> str:
    """One chromosome's distinct row keys of files alike in shape, as ``prs._normalize_scoring_columns`` names them."""
    harmonized, has_other, has_inferred = shape
    chrom_col, pos_col = ("hm_chr", "hm_pos") if harmonized else ("chr_name", "chr_position")
    other = "CAST(other_allele AS VARCHAR)" if has_other else "CAST(NULL AS VARCHAR)"
    inferred = "NULLIF(CAST(hm_inferOtherAllele AS VARCHAR), '')" if has_inferred else "CAST(NULL AS VARCHAR)"
    return f"""
        SELECT DISTINCT TRY_CAST({pos_col} AS BIGINT) AS pos, CAST(effect_allele AS VARCHAR) AS effect_allele,
            {other} AS other_allele, COALESCE(NULLIF({other}, ''), {inferred}) AS other_candidates,
            {has_other} AS has_other
        FROM {_sql_files(paths)}
        WHERE regexp_replace(CAST({chrom_col} AS VARCHAR), '^chr', '', 'i') = '{chrom}'
            AND TRY_CAST({pos_col} AS BIGINT) IS NOT NULL
    """


def _decide_sql() -> str:
    """The table's rows for the keys in ``row_keys`` against the panel records in ``row_panel``."""
    return f"""
    WITH flipped AS (
        SELECT u.pos, u.has_other, u.effect_allele AS ea, u.other_allele AS oa, u.other_candidates AS cand,
            COALESCE({flip_case_sql('u', 's')}, false) AS flips
        FROM (SELECT * REPLACE (upper(effect_allele) AS effect_allele, upper(other_allele) AS other_allele),
                     effect_allele AS raw_effect, other_allele AS raw_other FROM row_keys) u
        LEFT JOIN row_sites s ON s.pos = u.pos
    ),
    rows AS (
        SELECT DISTINCT pos, has_other,
            CASE WHEN flips THEN sf_comp(ea) ELSE ea END AS effect_allele,
            CASE WHEN flips THEN sf_comp(oa) ELSE oa END AS other_allele,
            CASE WHEN flips THEN sf_comp(oa) ELSE upper(cand) END AS other_candidates
        FROM flipped
    ),
    several AS (SELECT pos, count(DISTINCT "REF") > 1 AS many FROM row_panel GROUP BY pos),
    hits AS (
        SELECT r.*, p."REF" AS ref, p."ALT" AS alt, r.effect_allele = p."ALT" AS effect_is_alt
        FROM rows r JOIN row_panel p ON p.pos = r.pos
        WHERE length(r.effect_allele) <= {_MAX_ALLELE_LEN} AND coalesce(length(r.other_allele), 0) <= {_MAX_ALLELE_LEN}
            AND CASE WHEN r.has_other
                THEN (r.effect_allele = p."ALT" AND r.other_allele = p."REF")
                    OR (r.effect_allele = p."REF" AND r.other_allele = p."ALT")
                ELSE r.effect_allele = p."ALT" OR r.effect_allele = p."REF" END
    ),
    own AS (
        SELECT * FROM hits
        QUALIFY row_number() OVER (
            PARTITION BY pos, has_other, effect_allele, other_allele, other_candidates
            ORDER BY (length(ref) > 1 OR length(alt) > 1),
                NOT coalesce(list_contains(string_split(other_candidates, '/'), CASE WHEN effect_is_alt THEN ref ELSE alt END), false),
                ref, alt
        ) = 1
    ),
    kinds AS (
        SELECT *, CASE WHEN NOT has_other AND NOT effect_is_alt THEN length(ref) = 1 AND length(alt) = 1 END AS counted_snv,
            length(effect_allele) = 1 AND coalesce(regexp_full_match(other_candidates, '[^/]?(/[^/]?)*'), true) AS looks_snv
        FROM own
    )
    SELECT r.pos, r.effect_allele, r.other_allele, r.other_candidates, r.has_other,
        any_value(o.ref) AS ref, bool_or(o.ref IS NOT NULL) AS matched,
        any_value(o.counted_snv) AS counted_snv
    FROM rows r
    JOIN several s ON s.pos = r.pos
    LEFT JOIN kinds o ON o.pos = r.pos AND o.has_other = r.has_other AND o.effect_allele = r.effect_allele
        AND o.other_allele IS NOT DISTINCT FROM r.other_allele
        AND o.other_candidates IS NOT DISTINCT FROM r.other_candidates
    WHERE s.many OR o.ref IS NULL OR o.counted_snv <> o.looks_snv
    GROUP BY ALL
    """


def _pgs_id(path: Path) -> str:
    return path.name.split("_hmPOS_")[0]


def build_panel_row_table(
    scores_dir: Path,
    pvar_parquet: Path,
    out_path: Path,
    genome_build: str = "GRCh38",
    *,
    pgs_ids: list[str] | None = None,
    chroms: list[str] | None = None,
    memory_limit: str | None = None,
    threads: int | None = None,
    log: Callable[[str], None] | None = None,
) -> PanelRowBuildStats:
    """Build the table from every cached scoring parquet of a build, a chromosome at a time.

    A scoring file that cannot be read is counted in ``n_failed`` and left out. The table
    is written beside ``out_path`` and renamed, so a failed build replaces nothing.
    """
    emit = log or (lambda _msg: None)
    files = sorted(scores_dir.glob(f"*_hmPOS_{genome_build}.parquet"))
    if pgs_ids is not None:
        wanted = set(pgs_ids)
        files = [p for p in files if _pgs_id(p) in wanted]
    stats = PanelRowBuildStats(genome_build=genome_build, out_path=str(out_path), n_files=len(files))
    by_shape: dict[tuple[bool, bool, bool], list[Path]] = {}
    for path in files:
        try:
            shape = _file_shape(path)
        except (pl.exceptions.ComputeError, OSError) as exc:
            stats.n_failed += 1
            stats.failed_ids.append(_pgs_id(path))
            emit(f"Panel rows {genome_build}: {_pgs_id(path)} unreadable ({type(exc).__name__}: {exc}); left out")
            continue
        if shape is None:
            stats.n_skipped += 1
        else:
            stats.n_ok += 1
            by_shape.setdefault(shape, []).append(path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = out_path.parent / f"_panel_rows_work_{genome_build}"
    if work.exists():
        shutil.rmtree(work)
    (work / "spill").mkdir(parents=True)
    con = duckdb.connect()
    try:
        if memory_limit:
            con.execute(f"SET memory_limit = '{memory_limit}'")
        if threads:
            con.execute(f"SET threads = {int(threads)}")
        con.execute(f"SET temp_directory = '{work / 'spill'}'")
        con.execute("SET preserve_insertion_order = false")
        register_macros(con)
        if chroms is None:
            # A panel lists thousands of alternate contigs; only those a score names are read.
            named = " UNION ".join(_contigs_sql(paths, shape) for shape, paths in by_shape.items())
            chroms = [] if not by_shape else [str(r[0]) for r in con.execute(
                f"SELECT DISTINCT {PANEL_CHROM_SQL} AS c FROM read_parquet('{pvar_parquet}') WHERE c IN ({named}) ORDER BY c"
            ).fetchall()]
        parts: list[Path] = []
        for index, chrom in enumerate(chroms, start=1):
            started = time.monotonic()
            keys = " UNION ".join(f"({_keys_sql(paths, shape, chrom)})" for shape, paths in by_shape.items())
            con.execute(f"CREATE OR REPLACE TEMP TABLE row_keys AS {keys}")
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE row_panel AS
                SELECT p.chrom, p."POS"::BIGINT AS pos, p."POS", p."REF", p."ALT"
                FROM (SELECT * FROM read_parquet('{pvar_parquet}') WHERE {PANEL_CHROM_SQL} = '{chrom}') p
                SEMI JOIN row_keys k ON k.pos = p."POS"
            """)
            source = '(SELECT chrom, "POS", "REF", "ALT" FROM row_panel)'
            con.execute(f"CREATE OR REPLACE TEMP TABLE row_sites AS {site_bits_sql(source)}")
            part = work / f"part_{index:03d}.parquet"
            con.execute(
                f"COPY (SELECT '{chrom}' AS chrom, d.* FROM ({_decide_sql()}) d "
                f"ORDER BY pos, effect_allele, other_allele, other_candidates, has_other) TO '{part}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            parts.append(part)
            n_keys = con.execute("SELECT count(*) FROM row_keys").fetchone()[0]
            n_ref, n_out, n_kind = con.execute(
                "SELECT count(*) FILTER (matched), count(*) FILTER (NOT matched), "
                "count(*) FILTER (NOT counted_snv AND length(effect_allele) = 1) "
                f"FROM read_parquet('{part}')"
            ).fetchone()
            stats.n_keys += n_keys
            stats.n_with_ref += n_ref
            stats.n_unmatched += n_out
            stats.n_other_kind += n_kind
            emit(
                f"Panel rows {genome_build}: chr{chrom} {index}/{len(chroms)} ({index / len(chroms):.0%}), {n_keys} row keys, "
                f"{n_ref} with their own REF, {n_out} the panel does not match, "
                f"{n_kind} bases counted on an insertion, {time.monotonic() - started:.0f}s"
            )
        tmp_out = out_path.with_name(f".{out_path.name}.tmp")
        schema = {c: pl.Utf8 for c in PANEL_ROW_COLUMNS} | {"pos": pl.Int64, "has_other": pl.Boolean, "matched": pl.Boolean, "counted_snv": pl.Boolean}
        if parts:
            pl.scan_parquet(parts).select(PANEL_ROW_COLUMNS).cast(schema).sink_parquet(tmp_out, compression="zstd", compression_level=9)
        else:
            pl.DataFrame(schema=schema).write_parquet(tmp_out)
        tmp_out.replace(out_path)
    finally:
        con.close()
        shutil.rmtree(work, ignore_errors=True)
    return stats
