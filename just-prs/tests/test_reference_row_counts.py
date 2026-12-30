"""One scoring row counts once in the reference panel, however many panel records hold its allele.

The panel splits a multi-allelic site into one record per ALT, and an indel site can hold
both directions (T>TAA and TAA>T). Each used to add the row's weight again for every record
(https://github.com/dna-seq/just-prs/issues/13). The expected scores here are counted from the
alleles each sample carries, never from the code under test. The panel is a real .pgen, written here.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from just_prs.reference import (
    _compute_reference_match_metadata,
    _ResolvedRefPanel,
    compute_reference_prs_polars,
    match_scoring_to_pvar,
    matched_rows_panel_id,
    parse_pvar,
)

pgenlib = pytest.importorskip("pgenlib")
zstd = pytest.importorskip("zstandard")

SAMPLES = ["s0", "s1", "s2", "s3"]
# (chrom, pos, ref, alt) and each sample's ALT count. Site 100: s0 A/A, s1 A/C, s2 A/T, s3 C/T.
RECORDS = [
    ("1", 100, "A", "C", [0, 1, 0, 1]),
    ("1", 100, "A", "T", [0, 0, 1, 1]),
    # Site 200 is an SNV plus an insertion after the same base: s3 carries the insertion twice.
    ("1", 200, "G", "A", [0, 1, 2, 0]),
    ("1", 200, "G", "GTT", [0, 0, 0, 2]),
    # Site 300 holds an insertion and a deletion with the same allele pair.
    ("1", 300, "T", "TAA", [0, 1, 2, 0]),
    ("1", 300, "TAA", "T", [0, 0, 0, 1]),
    ("1", 400, "C", "G", [2, 1, 0, 0]),
    # Non-PAR X, split; s2 and s3 are men, a haploid call is stored as 0 or 2. s0 C/T, s1 A/C, s2 C, s3 A.
    ("X", 5_000_000, "A", "C", [1, 1, 2, 0]),
    ("X", 5_000_000, "A", "T", [1, 0, 0, 0]),
]


@pytest.fixture
def panel_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "panel"
    directory.mkdir()
    stem = directory / "GRCh38_tiny_ALL"
    with pgenlib.PgenWriter(
        str(stem.with_suffix(".pgen")).encode(), len(SAMPLES), variant_ct=len(RECORDS), nonref_flags=False,
    ) as writer:
        for *_, alt_counts in RECORDS:
            writer.append_biallelic(np.array(alt_counts, dtype=np.int8))
    pvar = "#CHROM\tPOS\tID\tREF\tALT\n" + "".join(
        f"{c}\t{p}\t{c}:{p}:{r}:{a}\t{r}\t{a}\n" for c, p, r, a, _ in RECORDS
    )
    Path(f"{stem}.pvar.zst").write_bytes(zstd.ZstdCompressor().compress(pvar.encode()))
    stem.with_suffix(".psam").write_text(
        "#IID\tSEX\tSuperPop\tPopulation\n" + "".join(
            f"{s}\t{sex}\tEUR\tCEU\n" for s, sex in zip(SAMPLES, [2, 2, 1, 1], strict=True)
        )
    )
    return directory


def _scoring_file(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "PGS999999.parquet"
    pl.DataFrame(rows).with_columns(pl.col("hm_chr").cast(pl.Utf8), pl.col("hm_pos").cast(pl.Int64)).write_parquet(path)
    return path


def _row(chrom: str, pos: int, effect: str, weight: float = 1.0, **extra: object) -> dict[str, object]:
    return {"hm_chr": chrom, "hm_pos": pos, "effect_allele": effect, "effect_weight": weight, **extra}


def _score(tmp_path: Path, panel_dir: Path, rows: list[dict[str, object]]) -> pl.DataFrame:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return compute_reference_prs_polars(
        pgs_id="PGS999999", scoring_file=_scoring_file(tmp_path, rows), ref_dir=panel_dir, out_dir=out,
        genome_build="GRCh38",
    ).sort("iid")


@pytest.mark.parametrize(("rows", "expected"), [
    # The reference allele of a split site: exactly the A each sample carries.
    ([_row("1", 100, "A")], [2, 1, 1, 0]),
    ([_row("1", 100, "A", -0.5)], [-1, -0.5, -0.5, 0]),
    # A base beside an insertion: the SNV record answers, the insertion keeps the G before it.
    ([_row("1", 200, "G")], [2, 1, 0, 2]),
    # One allele pair in both directions: one record, the one the sample engine also takes (REF order).
    ([_row("1", 300, "TAA", other_allele="T")], [0, 1, 2, 0]),
    ([_row("1", 300, "T", other_allele="TAA")], [2, 1, 0, 2]),
    ([_row("1", 300, "TAA")], [0, 1, 2, 0]),
    # A row with one record is as it was; a scoring file may list a variant twice, and both rows count.
    ([_row("1", 400, "G")], [2, 1, 0, 0]),
    ([_row("1", 400, "G", 1.0), _row("1", 400, "G", 0.5)], [3, 1.5, 0, 0]),
    ([_row("1", 100, "A"), _row("1", 100, "A", 0.5), _row("1", 100, "T")], [3, 1.5, 2.5, 1]),
])
def test_each_row_counts_once(
    tmp_path: Path, panel_dir: Path, rows: list[dict[str, object]], expected: list[float],
) -> None:
    scores = _score(tmp_path, panel_dir, rows)
    assert scores["score"].to_list() == pytest.approx(expected)
    assert scores["variants_matched"].unique().to_list() == [len(rows)]
    assert scores["match_rate"].unique().to_list() == [1.0]


def test_split_site_on_a_mans_x(tmp_path: Path, panel_dir: Path) -> None:
    """Sites carried: s0 C/T, s1 A/C, s2 C, s3 A. A man's one copy counts once under ``copies``."""
    scores = _score(tmp_path, panel_dir, [_row("X", 5_000_000, "A")])
    assert scores["score_copies"].to_list() == pytest.approx([0, 1, 0, 1])
    assert scores["score_dosage_compensation"].to_list() == pytest.approx([0, 1, 0, 2])
    assert scores["variants_matched_sex_linked"].unique().to_list() == [1]


def test_per_dosage_weights_take_one_record(tmp_path: Path, panel_dir: Path) -> None:
    """A weight per dosage does not add across records, so the first record alone answers (REF, ALT order)."""
    row = {
        "hm_chr": "1", "hm_pos": 100, "effect_allele": "A",
        "dosage_0_weight": 0.0, "dosage_1_weight": 1.0, "dosage_2_weight": 5.0,
    }
    scores = _score(tmp_path, panel_dir, [row])
    assert scores["score"].to_list() == pytest.approx([5, 1, 5, 1])
    assert scores["variants_matched"].unique().to_list() == [1]


@pytest.mark.parametrize("chunk", ["1", "2", "1000"])
def test_polars_and_duckdb_matchers_agree(
    tmp_path: Path, panel_dir: Path, monkeypatch: pytest.MonkeyPatch, chunk: str,
) -> None:
    from just_prs.prs import _normalize_scoring_columns

    monkeypatch.setenv("PRS_SCORING_JOIN_CHUNK_SIZE", chunk)
    rows = [_row("1", 100, "A"), _row("1", 200, "G"), _row("1", 300, "TAA"), _row("1", 400, "G"), _row("1", 100, "A")]
    scoring = _normalize_scoring_columns(pl.scan_parquet(_scoring_file(tmp_path, rows)))
    panel = _ResolvedRefPanel(panel_dir)
    columns = ["variant_idx", "effect_allele", "effect_weight", "effect_is_alt", "counts_row"]
    duck = panel.match_scoring(scoring).select(columns).sort(columns)
    plain = match_scoring_to_pvar(parse_pvar(panel.pvar_zst_path), scoring.collect()).select(columns).sort(columns)
    assert duck.equals(plain)
    assert duck["counts_row"].sum() == len(rows)


# --- The matched-row manifest and provenance published with each curve (#17) ---------------

ALT_COUNTS = {f"{c}:{p}:{r}:{a}": counts for c, p, r, a, counts in RECORDS}


def test_manifest_reproduces_the_score(tmp_path: Path, panel_dir: Path) -> None:
    """Every sample's score is the sum, over the manifest's rows, of weight times the effect-allele dose
    read from the panel record the row names: nothing else went into it."""
    rows = [_row("1", 100, "A", 1.0), _row("1", 200, "G", 0.5), _row("1", 300, "T", 2.0),
            _row("1", 400, "G", 3.0), _row("1", 999, "A", 7.0)]
    scores = _score(tmp_path, panel_dir, rows)
    stored = pl.read_parquet(tmp_path / "out" / "matched_rows.parquet")
    # Every record of this panel has the canonical ID, which the manifest leaves out.
    assert stored["panel_id"].null_count() == stored.height
    manifest = stored.with_columns(matched_rows_panel_id())

    assert manifest.filter(pl.col("role") == "scored").height == scores["variants_matched"][0] == 4
    assert set(manifest["role"].unique()) == {"scored", "other_alt_subtracted"}
    assert set(manifest["scoring_row"]) == {0, 1, 2, 3}
    expected = [0.0] * len(SAMPLES)
    for row in manifest.iter_rows(named=True):
        for i, alt in enumerate(ALT_COUNTS[row["panel_id"]]):
            expected[i] += row["effect_weight"] * (alt if row["effect_is_alt"] else 2 - alt)
    assert scores["score"].to_list() == pytest.approx(expected)


def test_provenance_names_the_scoring_file_and_manifest(tmp_path: Path, panel_dir: Path) -> None:
    from just_prs.io_utils import sha256_file
    from just_prs.reference import MATCHED_ROWS_VERSION, generator_identity

    scores = _score(tmp_path, panel_dir, [_row("1", 400, "G", 3.0)])
    first = scores.row(0, named=True)
    assert first["scoring_file_sha256"] == sha256_file(tmp_path / "PGS999999.parquet")
    assert first["scoring_source_sha256"] is None  # no download was recorded for this file
    assert first["matched_rows_version"] == MATCHED_ROWS_VERSION
    assert first["matched_rows_sha256"] == sha256_file(tmp_path / "out" / "matched_rows.parquet")
    assert (first["just_prs_version"], first["just_prs_commit"]) == generator_identity()
    assert scores.select(pl.col("scoring_file_sha256").n_unique()).item() == 1


def test_source_record_follows_the_parquet(tmp_path: Path) -> None:
    """A record is kept for the parquet it was written for, and dropped once the parquet changes."""
    import gzip

    from just_prs.io_utils import sha256_file
    from just_prs.scoring import record_scoring_source_by_name, scoring_source_record

    scores = tmp_path / "scores"
    scores.mkdir()
    gz = scores / "PGS999999_hmPOS_GRCh38.txt.gz"
    gz.write_bytes(gzip.compress(b"hm_chr\thm_pos\n1\t400\n"))
    parquet = _scoring_file(scores, [_row("1", 400, "G")]).rename(scores / "PGS999999_hmPOS_GRCh38.parquet")

    written = record_scoring_source_by_name(gz, parquet)
    assert written is not None
    read = scoring_source_record(parquet)
    assert read == written
    assert read.source_sha256 == sha256_file(gz)
    assert read.source_url is not None and read.source_url.endswith("/PGS999999_hmPOS_GRCh38.txt.gz")
    assert not any(p.suffix == ".json" for p in scores.iterdir())  # the scores folder stays parquet only

    _scoring_file(scores, [_row("1", 400, "C")]).rename(parquet)
    assert scoring_source_record(parquet) is None
    assert record_scoring_source_by_name(scores / "custom.txt.gz", parquet) is None


def test_cached_score_without_its_manifest_is_stale(tmp_path: Path, panel_dir: Path) -> None:
    from just_prs.reference import _cached_scores_current

    scores = _score(tmp_path, panel_dir, [_row("1", 400, "G", 3.0)])
    cached = tmp_path / "out" / "scores.parquet"
    scores.write_parquet(cached)
    assert _cached_scores_current(cached)
    (tmp_path / "out" / "matched_rows.parquet").write_bytes(b"truncated")
    assert not _cached_scores_current(cached)
    (tmp_path / "out" / "matched_rows.parquet").unlink()
    assert not _cached_scores_current(cached)
    scores.drop("matched_rows_version").write_parquet(cached)
    assert not _cached_scores_current(cached)


# Dominant / recessive rows (#23): the row's dose is assembled over its records as the
# additive sum counts it, then PLINK2 --score's formula applies: min(d, 1) / max(d - 1, 0).
# Effect-allele copies per sample are read off RECORDS above, never from the code.
@pytest.mark.parametrize(("rows", "expected"), [
    # 1:400 C>G, G copies [2, 1, 0, 0].
    ([_row("1", 400, "G", is_recessive="True")], [1, 0, 0, 0]),
    ([_row("1", 400, "G", is_dominant="True")], [1, 1, 0, 0]),
    # The REF of a split site, A copies [2, 1, 1, 0] = 2 - C - T over two records.
    ([_row("1", 100, "A", 2.0, is_recessive="True")], [2, 0, 0, 0]),
    ([_row("1", 100, "A", 2.0, is_dominant="True")], [2, 2, 2, 0]),
    # Mixed with an additive row (1:200 G copies [2, 1, 0, 2]).
    ([_row("1", 400, "G", is_recessive="True"), _row("1", 200, "G", 0.5, is_recessive="False")], [2, 0.5, 0, 1]),
    # Marked both: undefined, summed additively.
    ([_row("1", 400, "G", is_dominant="True", is_recessive="True")], [2, 1, 0, 0]),
])
def test_dominant_and_recessive_rows(
    tmp_path: Path, panel_dir: Path, rows: list[dict[str, object]], expected: list[float],
) -> None:
    rows = [{"is_dominant": "False", "is_recessive": "False", **r} for r in rows]
    scores = _score(tmp_path, panel_dir, rows)
    assert scores["score"].to_list() == pytest.approx(expected)
    # Diploid rows: every coding agrees.
    assert scores["score_copies"].to_list() == pytest.approx(expected)
    assert scores["score_dosage_compensation"].to_list() == pytest.approx(expected)
    assert scores["variants_matched"].unique().to_list() == [len(rows)]
    modelled = sum(
        1 for r in rows if (r["is_dominant"] == "True") != (r["is_recessive"] == "True")
    )
    assert scores["formula_terms_modelled"].unique().to_list() == [modelled]


def test_formula_row_off_the_diploid_genome_adds_nothing(tmp_path: Path, panel_dir: Path) -> None:
    """A man's non-PAR X has one copy: a recessive row there has no formula and adds 0 in every coding."""
    rows = [
        _row("X", 5_000_000, "A", is_recessive="True"),
        _row("1", 400, "G", is_recessive="False"),
    ]
    scores = _score(tmp_path, panel_dir, rows)
    additive_only = [2, 1, 0, 0]
    assert scores["score"].to_list() == pytest.approx(additive_only)
    assert scores["score_copies"].to_list() == pytest.approx(additive_only)
    assert scores["score_dosage_compensation"].to_list() == pytest.approx(additive_only)
    # Nor is it matched, as in the sample engines: not in the counts, the manifest or a recount.
    assert scores["variants_matched"].unique().to_list() == [1]
    assert scores["match_rate"].unique().to_list() == [0.5]
    assert scores["variants_matched_one_copy"].unique().to_list() == [0]
    assert pl.read_parquet(tmp_path / "out" / "matched_rows.parquet")["scoring_row"].to_list() == [1]
    cache = tmp_path / "cache"
    cache.mkdir()
    _scoring_file(tmp_path, rows).rename(cache / "PGS999999_hmPOS_GRCh38.parquet")
    recount = _compute_reference_match_metadata("PGS999999", cache, "GRCh38", _ResolvedRefPanel(panel_dir))
    assert recount[:3] == (2, 1, 0.5)


def test_additive_era_curve_of_a_formula_score_is_stale(tmp_path: Path, panel_dir: Path) -> None:
    """Only a score with dominant / recessive rows is rescored; no global version bump (#23)."""
    from just_prs.reference import _cached_scores_current

    formula_rows = [_row("1", 400, "G", is_recessive="True")]
    plain_rows = [_row("1", 400, "G", is_recessive="False")]
    scores = _score(tmp_path, panel_dir, formula_rows)
    cached = tmp_path / "out" / "scores.parquet"
    formula_file = _scoring_file(tmp_path, formula_rows).rename(tmp_path / "formula.parquet")
    plain_file = _scoring_file(tmp_path, plain_rows).rename(tmp_path / "plain.parquet")
    scores.write_parquet(cached)
    assert _cached_scores_current(cached, formula_file)
    # Written before #23: no formula_terms_modelled.
    scores.drop("formula_terms_modelled").write_parquet(cached)
    assert not _cached_scores_current(cached, formula_file)
    assert _cached_scores_current(cached, plain_file)
    assert _cached_scores_current(cached)


@pytest.mark.parametrize("chunk", ["1", "1000"])
def test_split_site_formula_row_across_join_chunks(
    tmp_path: Path, panel_dir: Path, monkeypatch: pytest.MonkeyPatch, chunk: str,
) -> None:
    """The split-site row's records are assembled whatever the scoring join's chunking."""
    monkeypatch.setenv("PRS_SCORING_JOIN_CHUNK_SIZE", chunk)
    rows = [
        {"is_dominant": "False", "is_recessive": "False", **_row("1", 400, "G")},
        {"is_dominant": "False", "is_recessive": "True", **_row("1", 100, "A", 2.0)},
    ]
    scores = _score(tmp_path, panel_dir, rows)
    # additive 1:400 G [2, 1, 0, 0] + recessive A copies [2, 1, 1, 0] -> [2, 0, 0, 0]
    assert scores["score"].to_list() == pytest.approx([4, 1, 0, 0])
