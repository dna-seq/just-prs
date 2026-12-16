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

from just_prs.reference import _ResolvedRefPanel, compute_reference_prs_polars, match_scoring_to_pvar, parse_pvar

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
