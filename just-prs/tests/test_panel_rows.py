"""The per-row panel table (#24): the REF a curve used for a row, and whether it counted the row.

Ground truth is the curve's own matcher, ``match_scoring_to_pvar``: every row of every file
shape must read the same through the table as through it.
"""

from itertools import product
from pathlib import Path

import polars as pl
import pytest

from just_prs.hf import ensure_panel_rows
from just_prs.panel_rows import PANEL_ROW_COLUMNS, PANEL_ROW_KEY, build_panel_row_table
from just_prs.contributions import extract_prs_contributions
from just_prs.prs import (
    GenotypeInputMode, _normalize_scoring_columns, compute_prs, compute_prs_duckdb, prepare_reference_universe,
)
from just_prs.reference import match_scoring_to_pvar
from just_prs.sample_scores.fingerprints import reference_universe_fingerprint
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


def _universe(root: Path, panel: pl.DataFrame) -> Path:
    """The published universe of these places: one REF per place, none where the panel has several."""
    folder = root / "reference"
    folder.mkdir()
    path = folder / "reference_allele_universe.parquet"
    (
        panel.with_columns(pl.col("chrom").replace({"PAR1": "X"}))
        .group_by("chrom", pl.col("POS").alias("pos")).agg(pl.col("REF").unique().alias("refs"))
        .with_columns(pl.when(pl.col("refs").list.len() == 1).then(pl.col("refs").list.first()).alias("ref"))
        .select(pl.lit("GRCh38").alias("genome_build"), "chrom", "pos", "ref",
                pl.when(pl.col("ref").is_null()).then(pl.lit("unresolved")).otherwise(pl.lit("panel")).alias("ref_source"))
        .write_parquet(path)
    )
    return path


@pytest.mark.parametrize("pgs_id", ["PGS900001", "PGS900002", "PGS900003"])
def test_a_person_without_records_scores_as_a_homozygous_reference_person_on_the_curve(
    built: tuple[pl.DataFrame, pl.DataFrame, dict[str, Path]], tmp_path: Path, pgs_id: str,
) -> None:
    """#24: an absent row at a place with several REFs was unscorable while the curve counted it."""
    panel, table, files = built
    path = _universe(tmp_path, panel)
    genotypes = pl.DataFrame({"chrom": ["2"], "pos": [1], "ref": ["A"], "alt": ["C"], "GT": ["0/1"], "genotype": [["A", "C"]]})
    genotypes.write_parquet(tmp_path / "person.parquet")
    scoring = pl.read_parquet(files[pgs_id]).filter(pl.col("effect_allele").is_not_null()).with_row_index("n")
    scoring = scoring.with_columns((pl.col("n") + 1).cast(pl.Float64).alias("effect_weight")).drop("n")
    scoring_path = tmp_path / f"{pgs_id}_hmPOS_GRCh38.parquet"
    scoring.write_parquet(scoring_path)
    rows = _normalize_scoring_columns(pl.scan_parquet(scoring_path)).collect()
    flat = panel.with_columns(pl.col("chrom").replace({"PAR1": "X"}))
    flips = decide_strand_flips(normalized_rows_for_flips(rows.lazy(), pgs_id), flat)
    truth = match_scoring_to_pvar(flat, rows).filter("counts_row")
    doses = {w: 0.0 if is_alt else 2.0 for w, is_alt in truth.select("effect_weight", "effect_is_alt").iter_rows()}
    several = {w for w, *_ in truth.filter(pl.col("POS").is_in([300, 400, 600, 305, 405, 605])).select("effect_weight").iter_rows()}

    def score() -> tuple[dict[float, float | None], list]:
        universe = prepare_reference_universe(path)
        common = {
            "genome_build": "GRCh38", "pgs_id": pgs_id, "reference_universe": universe, "strand_flips": flips,
            "genotype_input_mode": GenotypeInputMode.VARIANT_ONLY, "sample_karyotype": "XX",
        }
        out = tmp_path / "contributions.parquet"
        extract_prs_contributions(vcf_path="", scoring_file=scoring_path, output=out,
                                  genotypes_parquet=tmp_path / "person.parquet", **common)
        read = dict(pl.read_parquet(out).select("effect_weight", "dosage").iter_rows())
        results = [
            engine(vcf_path="", scoring_file=scoring_path, genotypes_lf=genotypes.lazy(), **common)
            for engine in (compute_prs, compute_prs_duckdb)
        ]
        return read, results

    before, _ = score()
    # The third file's other_allele column is empty throughout: the curve matches none of it.
    assert bool(several) == (pgs_id != "PGS900003") and all(before.get(w) is None for w in several)
    table.write_parquet(path.with_name("panel_rows.parquet"))
    after, results = score()
    wrong = {w: (scoring.row(int(w) - 1), after.get(w), d) for w, d in doses.items() if after.get(w) != d}
    assert not wrong
    expected = sum(w * d for w, d in after.items() if d is not None)
    assert [r.score for r in results] == pytest.approx([expected, expected])
    assert results[0].variants_ref_resolved_panel == results[1].variants_ref_resolved_panel
    assert results[0].variants_assumed_hom_ref == results[1].variants_assumed_hom_ref


def test_the_table_is_part_of_what_a_published_score_was_computed_from(tmp_path: Path) -> None:
    """A checkpoint scored without the table, or with an older one, has another universe fingerprint."""
    universe = tmp_path / "reference_allele_universe.parquet"
    universe.write_bytes(b"universe")
    alone = reference_universe_fingerprint(universe)
    (tmp_path / "panel_rows_GRCh37.parquet").write_bytes(b"another build's")
    assert reference_universe_fingerprint(universe) == alone
    (tmp_path / "panel_rows.parquet").write_bytes(b"rows")
    first = reference_universe_fingerprint(universe)
    (tmp_path / "panel_rows.parquet").write_bytes(b"newer rows")
    assert len({alone, first, reference_universe_fingerprint(universe)}) == 3


def test_a_host_keeps_its_table_and_none_published_is_none(tmp_path: Path) -> None:
    """Real HF: an unreachable repository neither replaces a local table nor invents one."""
    pl.DataFrame({"chrom": ["1"]}).write_parquet(tmp_path / "panel_rows.parquet")
    before = (tmp_path / "panel_rows.parquet").read_bytes()
    for age in (24, 0):
        assert ensure_panel_rows(tmp_path, max_age_hours=age, repo_id="just-dna-seq/no-such-repo") == tmp_path / "panel_rows.parquet"
    assert (tmp_path / "panel_rows.parquet").read_bytes() == before
    assert ensure_panel_rows(tmp_path / "empty", repo_id="just-dna-seq/no-such-repo") is None
