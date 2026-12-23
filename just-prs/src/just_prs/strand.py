"""Strand-flipped SNV rows, decided once per scoring row against a reference panel's site alleles (#16).

Some scoring files give an SNV on the reverse strand: PGS003429's rsID-crosswalk rows carry
effect ``G`` at a site the panel holds as C>T. A sample record cannot tell such a row from a
locus restored from REF, a real third allele or an array's ``ref=alt`` homozygote, so the
decision is made here, from the panel's alleles at the row's position, and handed to every
matcher as one table. The rule follows the PGS Catalog calculator's defaults
(pgscatalog-match: flips on, ambiguous and multi-allelic sites off, an unflipped match first).

A row flips when, among the panel's SNV records at its position:

* the effect allele is absent and its complement present;
* the site is not palindromic (A and T, or C and G, among its alleles);
* the site holds at most two alleles;
* a one-base author ``other_allele`` is absent while its complement is present
  (a multi-base ``other_allele`` holds the row; ``hm_inferOtherAllele`` is not read,
  its strand being undocumented).

The table's grain is one distinct ``(pgs_id, chrom, pos, effect_allele, other_allele)`` key;
``other_allele`` is null for a row that gives none.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl

STRAND_FLIP_KEY: tuple[str, ...] = ("pgs_id", "chrom", "pos", "effect_allele", "other_allele")
STRAND_FLIP_COLUMNS: tuple[str, ...] = (*STRAND_FLIP_KEY, "flipped_effect_allele", "flipped_other_allele")

_COMPLEMENT: dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}

# Bit per base, so a site's alleles are one small integer: A=1 C=2 G=4 T=8.
_SQL_MACROS = """
CREATE OR REPLACE MACRO sf_bit(a) AS CASE a WHEN 'A' THEN 1 WHEN 'C' THEN 2 WHEN 'G' THEN 4 WHEN 'T' THEN 8 END;
CREATE OR REPLACE MACRO sf_comp(a) AS CASE a WHEN 'A' THEN 'T' WHEN 'T' THEN 'A' WHEN 'C' THEN 'G' WHEN 'G' THEN 'C' END;
CREATE OR REPLACE MACRO sf_altbits(alt) AS
    (CASE WHEN alt LIKE '%A%' THEN 1 ELSE 0 END) | (CASE WHEN alt LIKE '%C%' THEN 2 ELSE 0 END)
  | (CASE WHEN alt LIKE '%G%' THEN 4 ELSE 0 END) | (CASE WHEN alt LIKE '%T%' THEN 8 ELSE 0 END);
"""


def complement_expr(col: str | pl.Expr) -> pl.Expr:
    """The complementary base of a one-base A/C/G/T allele; null for anything else."""
    expr = pl.col(col) if isinstance(col, str) else col
    return expr.replace_strict(_COMPLEMENT, default=None, return_dtype=pl.Utf8)


def register_macros(con: duckdb.DuckDBPyConnection) -> None:
    """Create the SQL helpers ``sf_bit``, ``sf_comp`` and ``sf_altbits`` on a connection."""
    con.execute(_SQL_MACROS)


PANEL_CHROM_SQL = "(CASE WHEN chrom IN ('PAR1', 'PAR2') THEN 'X' ELSE chrom END)"
"""A panel contig as the scoring files name it: the pseudo-autosomal PAR1/PAR2 contigs are X."""


def site_bits_sql(pvar_source: str, positions_sql: str | None = None) -> str:
    """SQL selecting ``chrom, pos, k``: the A/C/G/T bit set of a panel's SNV records per position.

    ``pvar_source`` is a relation over a parsed pvar (``chrom``, ``POS``, ``REF``, ``ALT``),
    e.g. ``read_parquet('...')``. Only records with a one-base REF and one-base ALTs count.
    The panel's PAR1/PAR2 contigs are named X, as the matcher names them. ``positions_sql``,
    when given, selects ``chrom, pos`` pairs the result is limited to (a semi-join, so a
    75M-row panel is scanned once and never materialized).
    """
    restrict = (
        f"SEMI JOIN ({positions_sql}) sf_keep ON sf_keep.chrom = sf_p.chrom AND sf_keep.pos::BIGINT = sf_p.pos"
        if positions_sql
        else ""
    )
    return f"""
    SELECT sf_p.chrom, sf_p.pos, bit_or(sf_bit(sf_p.REF) | sf_altbits(sf_p.ALT))::UTINYINT AS k
    FROM (
        SELECT {PANEL_CHROM_SQL} AS chrom, POS::BIGINT AS pos, REF, ALT
        FROM {pvar_source}
        WHERE length(REF) = 1 AND sf_bit(REF) IS NOT NULL AND regexp_full_match(ALT, '[ACGT](,[ACGT])*')
    ) sf_p {restrict}
    GROUP BY sf_p.chrom, sf_p.pos
    """


def flip_case_sql(row: str = "r", site: str = "s") -> str:
    """SQL boolean: the row ``row`` (effect_allele, other_allele) flips at the site ``site`` (k)."""
    e, o, k = f"{row}.effect_allele", f"{row}.other_allele", f"{site}.k"
    return f"""(
        {k} IS NOT NULL
        AND sf_bit({e}) IS NOT NULL
        AND ({k} & sf_bit({e})) = 0
        AND ({k} & sf_bit(sf_comp({e}))) > 0
        AND NOT (({k} & 9) = 9 OR ({k} & 6) = 6)
        AND bit_count({k}) <= 2
        AND ({o} IS NULL OR (
            sf_bit({o}) IS NOT NULL AND ({k} & sf_bit({o})) = 0 AND ({k} & sf_bit(sf_comp({o}))) > 0
        ))
    )"""


def strand_flip_rows_sql(rows_source: str, sites_source: str) -> str:
    """SQL selecting the strand-flip table for scoring rows against site bit sets.

    ``rows_source`` yields ``pgs_id, chrom, pos, effect_allele, other_allele`` (upper-case,
    ``other_allele`` null when not given); ``sites_source`` yields ``chrom, pos, k``.
    """
    return f"""
    SELECT DISTINCT r.pgs_id, r.chrom, r.pos::BIGINT AS pos, r.effect_allele, r.other_allele,
        sf_comp(r.effect_allele) AS flipped_effect_allele,
        sf_comp(r.other_allele) AS flipped_other_allele
    FROM {rows_source} r
    JOIN {sites_source} s ON s.chrom = r.chrom AND s.pos = r.pos
    WHERE length(r.effect_allele) = 1 AND {flip_case_sql('r', 's')}
    """


def scoring_rows_for_flips(scoring_lf: pl.LazyFrame, pgs_id: str) -> pl.LazyFrame:
    """The key columns of a raw scoring file's one-base-effect rows, as the flip table keys them."""
    names = scoring_lf.collect_schema().names()
    if "hm_chr" in names and "hm_pos" in names:
        chrom, pos = pl.col("hm_chr"), pl.col("hm_pos")
    else:
        chrom, pos = pl.col("chr_name"), pl.col("chr_position")
    other = pl.col("other_allele") if "other_allele" in names else pl.lit(None, dtype=pl.Utf8)
    return (
        scoring_lf.select(
            pl.lit(pgs_id).alias("pgs_id"),
            chrom.cast(pl.Utf8).str.replace("(?i)^chr", "").alias("chrom"),
            pos.cast(pl.Int64, strict=False).alias("pos"),
            pl.col("effect_allele").cast(pl.Utf8).str.to_uppercase().alias("effect_allele"),
            other.cast(pl.Utf8).str.to_uppercase().alias("other_allele"),
        )
        .filter(pl.col("pos").is_not_null() & (pl.col("effect_allele").str.len_chars() == 1))
        .unique()
    )


def decide_strand_flips(
    scoring_rows: pl.DataFrame | pl.LazyFrame,
    pvar: Path | pl.DataFrame,
    *,
    memory_limit: str | None = None,
) -> pl.DataFrame:
    """The strand-flip table for scoring rows (``scoring_rows_for_flips`` output) against a panel.

    ``pvar`` is a parsed-pvar parquet (DuckDB scans it, so the panel is never
    materialized in Python) or an in-memory parsed pvar frame (``chrom``, ``POS``,
    ``REF``, ``ALT``).
    """
    rows = scoring_rows.collect() if isinstance(scoring_rows, pl.LazyFrame) else scoring_rows
    if rows.height == 0:
        return empty_strand_flips()
    con = duckdb.connect()
    try:
        if memory_limit:
            con.execute(f"SET memory_limit='{memory_limit}'")
        register_macros(con)
        con.register("flip_rows_in", rows.select(STRAND_FLIP_KEY).to_arrow())
        if isinstance(pvar, pl.DataFrame):
            con.register("flip_pvar_in", pvar.select("chrom", "POS", "REF", "ALT").to_arrow())
            pvar_source = "flip_pvar_in"
        else:
            pvar_source = f"read_parquet('{pvar}')"
        result = decide_strand_flips_on(con, "flip_rows_in", pvar_source)
    finally:
        con.close()
    return result.sort(["pgs_id", "chrom", "pos"])


def decide_strand_flips_on(
    con: duckdb.DuckDBPyConnection, rows_relation: str, pvar_source: str
) -> pl.DataFrame:
    """The flip table on an open connection with ``register_macros`` done.

    ``rows_relation`` holds the flip-table keys (``pgs_id, chrom, pos, effect_allele,
    other_allele``); ``pvar_source`` is any relation over a parsed pvar. The panel is
    semi-joined on the rows' positions, so only those sites are read.
    """
    sites = site_bits_sql(pvar_source, positions_sql=f"SELECT DISTINCT chrom, pos FROM {rows_relation}")
    return _typed(con.execute(strand_flip_rows_sql(rows_relation, f"({sites})")).pl())


def _typed(frame: pl.DataFrame) -> pl.DataFrame:
    """A flip table in the published column order and dtypes."""
    return frame.select(STRAND_FLIP_COLUMNS).cast(empty_strand_flips().schema)  # type: ignore[arg-type]


def empty_strand_flips() -> pl.DataFrame:
    """An empty flip table with the published schema."""
    return pl.DataFrame(
        schema={
            "pgs_id": pl.Utf8, "chrom": pl.Utf8, "pos": pl.Int64, "effect_allele": pl.Utf8,
            "other_allele": pl.Utf8, "flipped_effect_allele": pl.Utf8, "flipped_other_allele": pl.Utf8,
        }
    )


StrandFlips = pl.DataFrame | pl.LazyFrame | Path


def flips_for_score(strand_flips: StrandFlips | None, pgs_id: str | None) -> pl.DataFrame | None:
    """The flip rows of one score, or None when there are none (or no table, or no PGS ID)."""
    if strand_flips is None or not pgs_id:
        return None
    lf = pl.scan_parquet(strand_flips) if isinstance(strand_flips, Path) else strand_flips.lazy()
    rows = lf.filter(pl.col("pgs_id") == pgs_id).collect()
    return rows if rows.height else None


def normalized_rows_for_flips(scoring_norm: pl.LazyFrame, pgs_id: str) -> pl.LazyFrame:
    """The flip-table keys of a ``prs._normalize_scoring_columns`` frame's one-base-effect rows.

    The same keys as ``scoring_rows_for_flips`` on the raw file: the normalized frame
    takes its position from the same columns.
    """
    names = scoring_norm.collect_schema().names()
    other = pl.col("other_allele") if "other_allele" in names else pl.lit(None, dtype=pl.Utf8)
    return (
        scoring_norm.select(
            pl.lit(pgs_id).alias("pgs_id"),
            pl.col("chr_name_norm").cast(pl.Utf8).alias("chrom"),
            pl.col("chr_pos_norm").cast(pl.Int64).alias("pos"),
            pl.col("effect_allele").cast(pl.Utf8).str.to_uppercase().alias("effect_allele"),
            other.cast(pl.Utf8).str.to_uppercase().alias("other_allele"),
        )
        .filter(pl.col("pos").is_not_null() & (pl.col("effect_allele").str.len_chars() == 1))
        .unique()
    )


def apply_strand_flips(normalized_lf: pl.LazyFrame, flips: pl.DataFrame | None) -> pl.LazyFrame:
    """Complement the alleles of flipped rows in a ``prs._normalize_scoring_columns`` frame.

    Adds a boolean ``strand_flipped``. Rows are keyed on ``chr_name_norm``, ``chr_pos_norm``,
    the upper-cased ``effect_allele`` and the upper-cased ``other_allele`` (null-safe), so a
    file that lists one position twice with different alleles flips only the matching row.
    On a flipped row the effect allele, a one-base ``other_allele`` and a one-base author
    ``reference_allele`` (given on the same strand as the file) become their complements;
    ``other_candidates`` becomes the flipped author ``other_allele`` (null when the file gives
    none: ``hm_inferOtherAllele`` is not on a documented strand) and ``effect_is_snv`` is
    True, since a row flips only at an SNV-only site. Row order is kept, so callers may
    slice the result in chunks.
    """
    if flips is None or flips.height == 0:
        return normalized_lf.with_columns(pl.lit(False).alias("strand_flipped"))
    names = normalized_lf.collect_schema().names()
    has_other = "other_allele" in names
    keys = flips.select(
        pl.col("chrom").cast(pl.Utf8).alias("chr_name_norm"),
        pl.col("pos").cast(pl.Int64).alias("chr_pos_norm"),
        pl.col("effect_allele").cast(pl.Utf8).alias("_sf_effect"),
        pl.col("other_allele").cast(pl.Utf8).alias("_sf_other"),
        pl.col("flipped_effect_allele").cast(pl.Utf8).alias("_sf_flipped_effect"),
        pl.col("flipped_other_allele").cast(pl.Utf8).alias("_sf_flipped_other"),
    ).unique(subset=["chr_name_norm", "chr_pos_norm", "_sf_effect", "_sf_other"]).lazy()
    other_key = pl.col("other_allele").str.to_uppercase() if has_other else pl.lit(None, dtype=pl.Utf8)
    joined = normalized_lf.with_columns(
        pl.col("effect_allele").str.to_uppercase().alias("_sf_effect"),
        other_key.alias("_sf_other"),
    ).join(
        keys,
        on=["chr_name_norm", "chr_pos_norm", "_sf_effect", "_sf_other"],
        how="left",
        nulls_equal=True,
        maintain_order="left",
    )
    flipped = pl.col("_sf_flipped_effect").is_not_null()
    updates = [
        pl.when(flipped).then(pl.col("_sf_flipped_effect")).otherwise(pl.col("effect_allele")).alias("effect_allele"),
        flipped.alias("strand_flipped"),
    ]
    if has_other:
        updates.append(
            pl.when(flipped).then(pl.col("_sf_flipped_other")).otherwise(pl.col("other_allele")).alias("other_allele")
        )
    if "reference_allele" in names:
        ref = pl.col("reference_allele")
        updates.append(
            pl.when(flipped & (ref.str.len_chars() == 1))
            .then(complement_expr(ref.str.to_uppercase()))
            .otherwise(ref)
            .alias("reference_allele")
        )
    if "other_candidates" in names:
        updates.append(
            pl.when(flipped).then(pl.col("_sf_flipped_other")).otherwise(pl.col("other_candidates")).alias("other_candidates")
        )
    if "effect_is_snv" in names:
        updates.append((flipped | pl.col("effect_is_snv")).alias("effect_is_snv"))
    return joined.with_columns(updates).drop(
        ["_sf_effect", "_sf_other", "_sf_flipped_effect", "_sf_flipped_other"]
    )
