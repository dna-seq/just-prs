"""The per-row panel table (#24): the REF a curve used for a row, and whether it counted the row.

Ground truth is the curve's own matcher, ``match_scoring_to_pvar``: every row of every file
shape must read the same through the table as through it.
"""

from itertools import product
from pathlib import Path

import polars as pl
import pytest

from just_prs.panel_rows import PANEL_ROW_COLUMNS, PANEL_ROW_KEY, build_panel_row_table
from just_prs.prs import _normalize_scoring_columns
from just_prs.reference import match_scoring_to_pvar
from just_prs.strand import apply_strand_flips, decide_strand_flips, normalized_rows_for_flips

SITES: dict[int, list[tuple[str, str]]] = {
    100: [("A", "G")],
    200: [("C", "T"), ("C", "CT")],  # one REF, two ALTs
    300: [("C", "CT"), ("CT", "C")],  # an indel pair both ways
    400: [("G", "A"), ("GA", "G"), ("GAA", "G")],
    500: [("A", "T")],  # palindromic: never flipped
    600: [("TAC", "T"), ("T", "C"), ("T", "G")],
}
ABSENT = 700
ALLELES = ("A", "C", "G", "T", "CT", "GA", "GAA", "TAC")


def _panel() -> pl.DataFrame:
    rows = [("1", pos, ref, alt) for pos, records in SITES.items() for ref, alt in records]
    rows += [("PAR1", pos + 5, ref, alt) for _, pos, ref, alt in rows]
    return pl.DataFrame(rows, schema=["chrom", "POS", "REF", "ALT"], orient="row").with_row_index("variant_idx").with_columns(
        pl.concat_str(["chrom", "POS", "REF", "ALT"], separator=":").alias("ID"))


def _files(scores: Path) -> dict[str, Path]:
    """Every allele pair at every place, in the three shapes a harmonized file comes in."""
    scores.mkdir()
    places = [("1", p) for p in (*SITES, ABSENT)] + [("X", p + 5) for p in SITES]
    pairs = [(e, o) for e, o in product(ALLELES, (*ALLELES, None)) if e != o] + [(None, "G")]
    both = pl.DataFrame(
        [(c, p, e, o) for (c, p), (e, o) in product(places, pairs)],
        schema={"hm_chr": pl.Utf8, "hm_pos": pl.Int64, "effect_allele": pl.Utf8, "other": pl.Utf8}, orient="row",
    ).with_columns(pl.lit(0.5).alias("effect_weight"))
    inferred = pl.when(pl.col("other").is_null()).then(pl.lit("C/CT")).otherwise(pl.col("other"))
    shapes = {
        "PGS900001": both.with_columns(pl.col("other").alias("other_allele"), pl.lit(None, dtype=pl.Utf8).alias("hm_inferOtherAllele")),
        "PGS900002": both.with_columns(inferred.alias("hm_inferOtherAllele")),
        "PGS900003": both.with_columns(pl.lit(None, dtype=pl.Utf8).alias("other_allele"), inferred.alias("hm_inferOtherAllele")),
    }
    out = {}
    for pgs_id, frame in shapes.items():
        out[pgs_id] = scores / f"{pgs_id}_hmPOS_GRCh38.parquet"
        frame.drop("other").write_parquet(out[pgs_id])
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Path]]:
    root = tmp_path_factory.mktemp("panel_rows")
    panel = _panel()
    panel.write_parquet(root / "pvar.parquet")
    files = _files(root / "scores")
    (root / "scores" / "PGS900004_hmPOS_GRCh38.parquet").write_bytes(b"cut short")
    lines: list[str] = []
    stats = build_panel_row_table(root / "scores", root / "pvar.parquet", root / "rows.parquet", log=lines.append)
    assert (stats.n_ok, stats.n_failed, stats.failed_ids) == (3, 1, ["PGS900004"])
    table = pl.read_parquet(root / "rows.parquet")
    assert (stats.n_with_ref, stats.n_unmatched) == (table["matched"].sum(), (~table["matched"]).sum())
    assert not list(root.glob("_panel_rows_work*")) and any("chrX" in line for line in lines)
    return panel, table, files


def test_every_row_reads_as_the_curve_read_it(built: tuple[pl.DataFrame, pl.DataFrame, dict[str, Path]]) -> None:
    panel, table, files = built
    panel = panel.with_columns(pl.col("chrom").replace({"PAR1": "X"}))
    places = panel.group_by(chrom="chrom", pos="POS").agg(pl.col("REF").n_unique().alias("n"), pl.col("REF").first().alias("one"))
    seen_several = seen_unmatched = seen_flipped = 0
    for pgs_id, path in files.items():
        rows = _normalize_scoring_columns(pl.scan_parquet(path)).collect()
        truth = match_scoring_to_pvar(panel, rows).filter("counts_row").select("_srow", pl.col("REF").alias("true_ref"))
        flips = decide_strand_flips(normalized_rows_for_flips(rows.lazy(), pgs_id), panel)
        flipped = apply_strand_flips(rows.lazy(), flips).collect()
        seen_flipped += flipped["strand_flipped"].sum()
        has_other = "other_allele" in flipped.columns
        keyed = flipped.select(
            "_srow", pl.col("chr_name_norm").alias("chrom"), pl.col("chr_pos_norm").alias("pos"), "effect_allele",
            pl.col("other_allele") if has_other else pl.lit(None, dtype=pl.Utf8).alias("other_allele"),
            "other_candidates", pl.lit(has_other).alias("has_other"),
        )
        read = (
            keyed.join(table, on=list(PANEL_ROW_KEY), how="left", nulls_equal=True)
            .join(places, on=["chrom", "pos"], how="left").join(truth, on="_srow", how="left")
            .with_columns(
                pl.coalesce("matched", pl.col("n").is_not_null()).alias("says_matched"),
                pl.when(pl.col("matched").is_null()).then("one").otherwise("ref").alias("says_ref"),
            )
        )
        assert read.height == rows.height
        assert read["says_matched"].to_list() == read["true_ref"].is_not_null().to_list()
        matched = read.filter(pl.col("true_ref").is_not_null())
        assert matched["says_ref"].to_list() == matched["true_ref"].to_list()
        seen_several += matched.filter(pl.col("n") > 1).height
        seen_unmatched += read.filter(~pl.col("says_matched")).height
    assert min(seen_several, seen_unmatched, seen_flipped) > 0


def test_the_table_holds_exceptions_only(built: tuple[pl.DataFrame, pl.DataFrame, dict[str, Path]]) -> None:
    _, table, _ = built
    assert table.columns == list(PANEL_ROW_COLUMNS)
    assert not table.select(PANEL_ROW_KEY).is_duplicated().any()
    assert (table["ref"].is_not_null() == table["matched"]).all()
    several = {p for p, records in SITES.items() if len({r for r, _ in records}) > 1}
    assert set(table.filter("matched", pl.col("chrom") == "1")["pos"]) == several
    assert ABSENT not in set(table["pos"])
