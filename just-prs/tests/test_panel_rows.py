"""The per-row panel table (#24): the REF a curve used for a row, and whether it counted the row.

Ground truth is the curve's own matcher, ``match_scoring_to_pvar``: every row of every file
shape must read the same through the table as through it.
"""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from just_prs.hf import ensure_panel_rows
from just_prs.panel_rows import PANEL_ROW_COLUMNS, PANEL_ROW_KEY, build_panel_row_table
from just_prs.contributions import extract_prs_contributions
from just_prs.prs import (
    GenotypeInputMode, _normalize_scoring_columns, compute_prs, compute_prs_duckdb, prepare_reference_universe,
)
from just_prs.prs_catalog import PRSCatalog
from just_prs.reference import compute_reference_prs_polars, match_scoring_to_pvar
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
    looks_snv = (pl.col("effect_allele").str.len_chars() == 1) & pl.col("other_candidates").fill_null("").str.contains(r"^[^/]?(/[^/]?)*$")
    told = table.filter("matched", pl.col("chrom") == "1")
    assert several <= set(told["pos"])
    # Elsewhere the place gives the REF, and a row is listed for the kind of record it was counted on.
    elsewhere = told.filter(~pl.col("pos").is_in(several))
    assert elsewhere.height and (elsewhere["counted_snv"] != elsewhere.select(looks_snv).to_series()).all()
    names_its_ref_only = pl.col("matched") & ~pl.col("has_other") & (pl.col("effect_allele") == pl.col("ref"))
    assert table.filter(pl.col("counted_snv").is_not_null()).equals(table.filter(names_its_ref_only))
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


FASTA_ONLY = 800  # the panel has no record here; the universe took its REF from the FASTA


def _universe_with_the_rest(root: Path, panel: pl.DataFrame) -> Path:
    """The universe with the places the panel lacks: one from the FASTA, one unresolved, one PAR place read as FASTA."""
    path = _universe(root, panel)
    extra = pl.DataFrame(
        [("GRCh38", "1", FASTA_ONLY, "A", "fasta"), ("GRCh38", "1", ABSENT, None, "unresolved")],
        schema=["genome_build", "chrom", "pos", "ref", "ref_source"], orient="row",
    )
    par = pl.col("chrom").eq("X") & pl.col("ref_source").eq("panel")
    pl.concat([pl.read_parquet(path).with_columns(
        # The real universe does not find the panel's PAR contigs: it reads their places as FASTA ones.
        pl.when(par).then(pl.lit("fasta")).otherwise("ref_source").alias("ref_source")), extra,
    ], how="diagonal_relaxed").write_parquet(path)
    return path


@pytest.mark.parametrize("mode", [GenotypeInputMode.VARIANT_ONLY, GenotypeInputMode.ALL_SITES])
@pytest.mark.parametrize("pgs_id", ["PGS900001", "PGS900002", "PGS900003"])
def test_the_curve_is_compared_with_the_rows_it_counted(
    built: tuple[pl.DataFrame, pl.DataFrame, dict[str, Path]], tmp_path: Path, pgs_id: str, mode: GenotypeInputMode,
) -> None:
    """#24, point 2: a row the panel lacks counts in the score and for nobody on the curve."""
    panel, table, files = built
    # PAR places inside the real region, so their FASTA label is read as the real one is.
    shift = 1_000_000
    par = pl.col("chrom").is_in(["PAR1", "X"])
    panel = panel.with_columns(pl.when(par).then(pl.col("POS") + shift).otherwise("POS").alias("POS"))
    table = table.with_columns(pl.when(par).then(pl.col("pos") + shift).otherwise("pos").alias("pos"))
    path = _universe_with_the_rest(tmp_path, panel)
    scoring = pl.read_parquet(files[pgs_id]).filter(pl.col("effect_allele").is_not_null())
    at_fasta = scoring.filter(pl.col("hm_pos") == 100, pl.col("hm_chr") == "1").with_columns(pl.lit(FASTA_ONLY, dtype=pl.Int64).alias("hm_pos"))
    scoring = pl.concat([scoring, at_fasta]).with_row_index("n").with_columns(
        pl.when(pl.col("hm_chr") == "X").then(pl.col("hm_pos") + shift).otherwise("hm_pos").alias("hm_pos"),
        (pl.col("n") + 1).cast(pl.Float64).alias("effect_weight"),
    ).drop("n")
    scoring_path = tmp_path / f"{pgs_id}_hmPOS_GRCh38.parquet"
    scoring.write_parquet(scoring_path)
    rows = _normalize_scoring_columns(pl.scan_parquet(scoring_path)).collect()
    flat = panel.with_columns(pl.col("chrom").replace({"PAR1": "X"}))
    own = match_scoring_to_pvar(flat, rows).filter("counts_row")
    counted = set(own["effect_weight"])
    # Heterozygous at every place, so a row outside the curve is a scored call there too.
    places = scoring.select(pl.col("hm_chr").alias("chrom"), pl.col("hm_pos").alias("pos")).unique().sort("chrom", "pos")
    person = places.with_columns(pl.lit("A").alias("ref"), pl.lit("G").alias("alt"), pl.lit("0/1").alias("GT"), pl.lit(["A", "G"]).alias("genotype"))
    person.write_parquet(tmp_path / "person.parquet")
    common = {
        "genome_build": "GRCh38", "pgs_id": pgs_id, "genotype_input_mode": mode, "sample_karyotype": "XX",
        "strand_flips": decide_strand_flips(normalized_rows_for_flips(rows.lazy(), pgs_id), flat),
    }

    def both() -> list:
        universe = prepare_reference_universe(path)
        return [
            compute_prs(vcf_path="", scoring_file=scoring_path, genotypes_lf=person.lazy(), reference_universe=universe, **common),
            compute_prs_duckdb(vcf_path="", scoring_file=scoring_path, genotypes_parquet=tmp_path / "person.parquet",
                               reference_universe=universe, **common),
        ]

    for unknown in both():  # without the per-row table a place's source proves nothing
        assert (unknown.panel_score, unknown.variants_outside_panel, unknown.weight_mass_outside_panel) == (None, None, None)
    table.write_parquet(path.with_name("panel_rows.parquet"))
    results = both()
    out = tmp_path / "contributions.parquet"
    extract_prs_contributions(vcf_path="", scoring_file=scoring_path, output=out, genotypes_parquet=tmp_path / "person.parquet",
                              reference_universe=prepare_reference_universe(path), **common)
    scored = [(w, d) for w, d in pl.read_parquet(out).select("effect_weight", "dosage").iter_rows() if d is not None]
    left_out = [w for w, _ in scored if w not in counted]
    # On the curve the person's A>G is that change or none. Not compared: a record from another
    # REF, and a PAR place, whose REF the universe does not have from the panel, unless the table
    # lists the row for its record's kind. A row that names no other allele loses a copy of its
    # REF to any ALT of the kind (SNV or not) it was counted on.
    names_other = pgs_id != "PGS900002"
    is_snv = (pl.col("REF").str.len_chars() == 1) & (pl.col("ALT").str.len_chars() == 1)
    listed = pl.lit(not names_other) & ~pl.col("effect_is_alt") & (is_snv != pl.col("effect_is_snv"))
    on_curve = {
        w: (float(alt == "G") if is_alt else 2.0 - ((alt == "G") if names_other else len(ref) == len(alt) == 1))
        for w, ref, alt, is_alt in own.filter((pl.col("chrom") == "1") | listed)
        .select("effect_weight", "REF", "ALT", "effect_is_alt").iter_rows()
        if ref == "A"
    }
    assert left_out and (len(left_out) < len(scored)) == bool(counted)
    for result in results:
        assert result.score == pytest.approx(sum(w * d for w, d in scored))
        assert result.panel_score == pytest.approx(sum(w * on_curve.get(w, d) for w, d in scored if w in counted))
        assert result.variants_outside_panel == len(left_out)
        assert result.weight_mass_outside_panel == pytest.approx(sum(left_out))


def test_only_the_panel_curve_reads_the_panel_sum() -> None:
    """The panel percentile is of ``panel_score``; a published mean / SD describes the full score."""
    catalog = PRSCatalog()
    curve = catalog.reference_distributions().filter(pl.col("superpopulation") == "EUR").sort("pgs_id").head(1).collect().row(0, named=True)
    pgs_id, mean, std = curve["pgs_id"], curve["mean"], curve["std"]
    on_mean = catalog.percentile_full(mean + 3 * std, pgs_id, panel_score=mean)
    assert (on_mean.method, on_mean.percentile, on_mean.z_score) == ("reference_panel", 50.0, 0.0)
    assert catalog.percentile_full(mean + 3 * std, pgs_id).z_score == pytest.approx(3.0)
    published = catalog.percentile_full(3.0, pgs_id, mean=0.0, std=1.0, panel_score=0.0)
    assert published.z_score == pytest.approx(3.0)
    assert catalog.percentile(mean + 3 * std, pgs_id, panel_score=mean) == (50.0, "reference_panel")


def test_a_place_labelled_fasta_is_not_proof_that_the_panel_lacks_it(tmp_path: Path) -> None:
    """The universe reads PAR places, and a place with several REFs, as ones the panel lacks.

    A PAR place whose rows all match is in neither table's exceptions; a row newer than the
    table at a place the table knows is unknown. Both stay in the sum; the place the panel
    really lacks does not.
    """
    par, several, lacks = 1_000_900, 300, 800
    panel = pl.DataFrame(
        [("PAR1", par, "A", "G"), ("1", several, "C", "CT"), ("1", several, "CT", "C")],
        schema=["chrom", "POS", "REF", "ALT"], orient="row",
    )
    panel.write_parquet(tmp_path / "pvar.parquet")
    rows = [("X", par, "G", "A", 1.0), ("1", several, "CT", "C", 2.0), ("1", lacks, "G", "A", 4.0)]
    schema = ["hm_chr", "hm_pos", "effect_allele", "other_allele", "effect_weight"]
    (tmp_path / "scores").mkdir()
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(tmp_path / "scores" / "PGS900010_hmPOS_GRCh38.parquet")
    build_panel_row_table(tmp_path / "scores", tmp_path / "pvar.parquet", tmp_path / "panel_rows.parquet")
    assert set(pl.read_parquet(tmp_path / "panel_rows.parquet")["pos"]) == {several}
    universe = tmp_path / "reference_allele_universe.parquet"
    pl.DataFrame(
        [("X", par, "A", "fasta"), ("1", several, "C", "fasta"), ("1", lacks, "A", "fasta")],
        schema=["chrom", "pos", "ref", "ref_source"], orient="row",
    ).write_parquet(universe)
    newer = tmp_path / "PGS900011_hmPOS_GRCh38.parquet"
    pl.DataFrame([*rows, ("1", several, "G", "C", 8.0)], schema=schema, orient="row").write_parquet(newer)
    person = pl.DataFrame({
        "chrom": ["X", "1", "1"], "pos": [par, several, lacks], "ref": ["A", "C", "A"], "alt": ["G", "G", "G"],
        "GT": ["1/1"] * 3, "genotype": [["G", "G"]] * 3,
    })
    for engine in (compute_prs, compute_prs_duckdb):
        result = engine(
            vcf_path="", scoring_file=newer, genotypes_lf=person.lazy(), pgs_id="PGS900011", sample_karyotype="XX",
            genotype_input_mode=GenotypeInputMode.VARIANT_ONLY, reference_universe=prepare_reference_universe(universe),
        )
        assert (result.variants_outside_panel, result.weight_mass_outside_panel) == (1, 4.0)
        assert result.score - result.panel_score == pytest.approx(8.0)


EVENT_SITES: dict[int, list[tuple[str, str]]] = {
    100: [("A", "G")],
    200: [("C", "T"), ("C", "CT")],
    300: [("T", "TTTTA"), ("TTTTA", "T")],  # #24's place: an insertion and a deletion of the same letters
    400: [("G", "A"), ("GA", "G"), ("GAA", "G")],
    600: [("TAC", "T"), ("T", "C"), ("T", "G")],
    900: [("CAA", "C"), ("CA", "C"), ("C", "CA")],
}
EVENT_ALLELES = ("A", "C", "G", "T", "CT", "GA", "GAA", "TAC", "TTTTA", "CA", "CAA", "CAAA")


def _written(records: list[tuple[str, str]], first: int | None, second: int | None, joined: bool) -> list[tuple[str, str, str]]:
    """One person's two alleles at a place as a caller writes them: a record each, or one that joins them."""
    called = sorted({i for i in (first, second) if i is not None})
    if not joined:
        return [(*records[i], "1/1" if first == second else "0/1") for i in called]
    if not called:
        return []
    longest = max((records[i][0] for i in called), key=len)
    alts = [records[i][1] + longest[len(records[i][0]):] for i in called]
    number = {None: 0, **{i: n for n, i in enumerate(called, 1)}}
    return [(longest, ",".join(alts), "/".join(str(n) for n in sorted((number[first], number[second]))))]


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("pgs_id", ["PGS900001", "PGS900002"])
def test_a_member_of_the_panel_gets_the_score_the_curve_gave_them(tmp_path: Path, pgs_id: str, joined: bool) -> None:
    """#24: the reader's record was matched by its letters, so a deletion was read as the insertion's reverse.

    Ground truth is ``compute_reference_prs_polars`` on a panel of people who carry every pair of
    alleles the places have; each of them, read from a file of their own, must score the same.
    """
    pgenlib = pytest.importorskip("pgenlib")
    zstd = pytest.importorskip("zstandard")
    people = [(a, b) for a in range(4) for b in range(a, 4)]  # 0 is the reference
    records = [(pos, i, ref, alt) for pos, site in EVENT_SITES.items() for i, (ref, alt) in enumerate(site)]
    allele = {(n, pos): tuple(None if x == 0 or x > len(site) else x - 1 for x in pair)
              for n, pair in enumerate(people) for pos, site in EVENT_SITES.items()}
    directory = tmp_path / "panel"
    directory.mkdir()
    stem = directory / "GRCh38_tiny_ALL"
    with pgenlib.PgenWriter(str(stem.with_suffix(".pgen")).encode(), len(people), variant_ct=len(records), nonref_flags=False) as writer:
        for pos, i, _, _ in records:
            writer.append_biallelic(np.array([allele[n, pos].count(i) for n in range(len(people))], dtype=np.int8))
    lines = "".join(f"1\t{pos}\t1:{pos}:{ref}:{alt}\t{ref}\t{alt}\n" for pos, _, ref, alt in records)
    Path(f"{stem}.pvar.zst").write_bytes(zstd.ZstdCompressor().compress(f"#CHROM\tPOS\tID\tREF\tALT\n{lines}".encode()))
    stem.with_suffix(".psam").write_text("#IID\tSEX\tSuperPop\tPopulation\n" + "".join(f"p{n}\t2\tEUR\tCEU\n" for n in range(len(people))))

    pairs = [(pos, e, o) for pos in EVENT_SITES for e, o in product(EVENT_ALLELES, EVENT_ALLELES) if e != o]
    scoring = pl.DataFrame(pairs, schema=["hm_pos", "effect_allele", "other"], orient="row").with_row_index("n").select(
        pl.lit("1").alias("hm_chr"), pl.col("hm_pos").cast(pl.Int64), "effect_allele",
        pl.col("other").alias("other_allele" if pgs_id == "PGS900001" else "hm_inferOtherAllele"),
        (pl.col("n") + 1).cast(pl.Float64).sqrt().alias("effect_weight"),
    )
    (tmp_path / "scores").mkdir()
    scoring_path = tmp_path / "scores" / f"{pgs_id}_hmPOS_GRCh38.parquet"
    scoring.write_parquet(scoring_path)
    (tmp_path / "out").mkdir()
    truth = compute_reference_prs_polars(
        pgs_id=pgs_id, scoring_file=scoring_path, ref_dir=directory, out_dir=tmp_path / "out", genome_build="GRCh38"
    )
    curve = dict(truth.select("iid", "score").iter_rows())

    panel = pl.DataFrame([("1", pos, ref, alt) for pos, _, ref, alt in records], schema=["chrom", "POS", "REF", "ALT"], orient="row")
    panel = panel.with_row_index("variant_idx").with_columns(pl.concat_str(["chrom", "POS", "REF", "ALT"], separator=":").alias("ID"))
    panel.write_parquet(tmp_path / "pvar.parquet")
    path = _universe(tmp_path, panel)
    build_panel_row_table(tmp_path / "scores", tmp_path / "pvar.parquet", path.with_name("panel_rows.parquet"))
    rows = _normalize_scoring_columns(pl.scan_parquet(scoring_path))
    common = {
        "vcf_path": "", "scoring_file": scoring_path, "genome_build": "GRCh38", "pgs_id": pgs_id, "sample_karyotype": "XX",
        "genotype_input_mode": GenotypeInputMode.VARIANT_ONLY, "reference_universe": prepare_reference_universe(path),
        "strand_flips": decide_strand_flips(normalized_rows_for_flips(rows, pgs_id), panel),
    }
    moved = 0
    for n in range(len(people)):
        called = [("1", pos, *r) for pos, site in EVENT_SITES.items() for r in _written(site, *allele[n, pos], joined)]
        person = pl.DataFrame([*called, ("2", 1, "A", "C", "0/1")], schema=["chrom", "pos", "ref", "alt", "GT"], orient="row")
        results = [engine(genotypes_lf=person.lazy(), **common) for engine in (compute_prs, compute_prs_duckdb)]
        assert [r.panel_score for r in results] == pytest.approx([curve[f"p{n}"]] * 2), people[n]
        assert results[0].score == pytest.approx(results[1].score)
        moved += abs(results[0].score - results[0].panel_score) > 1e-6
    assert moved


def test_an_arrays_two_letters_are_not_read_as_a_ref_and_an_alt(tmp_path: Path) -> None:
    """An array file writes the observed letters as ``ref`` and ``alt``: its rows keep the score's dose."""
    panel = pl.DataFrame([("1", 100, "A", "G"), ("1", 300, "C", "CT"), ("1", 300, "CT", "C")],
                         schema=["chrom", "POS", "REF", "ALT"], orient="row")
    panel.write_parquet(tmp_path / "pvar.parquet")
    (tmp_path / "scores").mkdir()
    scoring = tmp_path / "scores" / "PGS900020_hmPOS_GRCh38.parquet"
    pl.DataFrame({"hm_chr": ["1"], "hm_pos": [100], "effect_allele": ["A"], "other_allele": ["G"], "effect_weight": [1.0]}).write_parquet(scoring)
    path = _universe(tmp_path, panel)
    build_panel_row_table(tmp_path / "scores", tmp_path / "pvar.parquet", path.with_name("panel_rows.parquet"))
    for ref, alt, gt, dose in (("G", "G", "1/1", 0), ("G", "A", "0/1", 1), ("A", "A", "1/1", 2), ("A", "G", "0/1", 1)):
        person = pl.DataFrame({"chrom": ["1"], "pos": [100], "ref": [ref], "alt": [alt], "GT": [gt]})
        for engine in (compute_prs, compute_prs_duckdb):
            result = engine(vcf_path="", scoring_file=scoring, genotypes_lf=person.lazy(), pgs_id="PGS900020", sample_karyotype="XX",
                            genotype_input_mode=GenotypeInputMode.VARIANT_ONLY, reference_universe=prepare_reference_universe(path))
            assert (result.score, result.panel_score) == (dose, dose), (ref, alt)
