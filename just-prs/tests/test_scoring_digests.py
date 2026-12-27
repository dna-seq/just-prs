"""B3: the logical scoring digest published beside the file fingerprint.

The discriminating check is the real PGS002262 GRCh38 file reproducing the digest
just-dna-compiler pinned for it (vendored in ``fixtures/modules/metaprs_cad/pgs.csv``):
the column mapping is ours, the algorithm the format's.
"""

from __future__ import annotations

import csv
from pathlib import Path

import polars as pl
import pytest

from just_prs.sample_scores.digests import (
    DigestStatus,
    attach_scoring_digests,
    digest_function,
    fill_scoring_digests,
    load_scoring_digests,
    logical_scoring_digest,
)
from just_prs.sample_scores.engine import current_scoring_fingerprints
from just_prs.scoring import parquet_cache_is_readable, resolve_cache_dir, scoring_parquet_path

FIXTURES = Path(__file__).parent / "fixtures" / "modules"

digest_columns = digest_function()
pytestmark = pytest.mark.skipif(
    digest_columns is None, reason="just-dna-format < 0.15 has no scoring_digest_columns"
)


def _pinned_digest(pgs_id: str) -> str:
    with (FIXTURES / "metaprs_cad" / "pgs.csv").open() as handle:
        rows = {row["pgs_id"]: row for row in csv.DictReader(handle)}
    return next(value for value in rows[pgs_id].values() if value and value.startswith("jdf1:"))


def _terms(**overrides: list[object]) -> pl.DataFrame:
    base: dict[str, list[object]] = {
        "rsID": ["rs1", "rs2", "rs3"],
        "hm_rsID": ["rs1", "rs2", "rs3"],
        "hm_chr": ["1", "2", "X"],
        "hm_pos": [1000, 2000, 3000],
        "effect_allele": ["A", "C", "G"],
        "other_allele": ["G", "T", "A"],
        "effect_weight": [0.1, -0.25, 0.05],
        "hm_source": ["ENSEMBL", "ENSEMBL", "ENSEMBL"],
    }
    base.update(overrides)
    return pl.DataFrame(base)


def _digest(tmp_path: Path, frame: pl.DataFrame, name: str = "t.parquet"):
    path = tmp_path / name
    frame.write_parquet(path)
    assert digest_columns is not None
    return logical_scoring_digest(path, "PGS999901", "GRCh38", digest_columns)


def test_pgs002262_reproduces_the_compiler_pin() -> None:
    from just_prs.hf import pull_scoring_parquet

    scores = resolve_cache_dir() / "scores"
    path = scoring_parquet_path("PGS002262", scores, "GRCh38")
    if not parquet_cache_is_readable(path):
        pulled = pull_scoring_parquet("PGS002262", scores)
        assert pulled is not None, "PGS002262 is on the Hugging Face scoring mirror"
        path = pulled
    assert digest_columns is not None
    result = logical_scoring_digest(path, "PGS002262", "GRCh38", digest_columns)
    assert result.digest_status == DigestStatus.COMPUTED
    assert result.n_terms == 540
    assert result.scoring_digest == _pinned_digest("PGS002262")


def test_digest_follows_the_terms_not_the_file(tmp_path: Path) -> None:
    first = _digest(tmp_path, _terms(), "a.parquet")
    reordered = _digest(tmp_path, _terms().reverse(), "b.parquet")
    other_provenance = _digest(tmp_path, _terms(hm_source=["x", "y", "z"]), "c.parquet")
    new_weight = _digest(tmp_path, _terms(effect_weight=[0.1, -0.25, 0.06]), "d.parquet")
    assert first.digest_status == DigestStatus.COMPUTED
    assert first.scoring_digest == reordered.scoring_digest == other_provenance.scoring_digest
    assert new_weight.scoring_digest != first.scoring_digest


def test_an_unplaced_term_goes_by_its_rsid(tmp_path: Path) -> None:
    placed = _digest(tmp_path, _terms(), "a.parquet")
    # Without hm_pos the chromosome is dropped too, so the term is keyed by its rsID.
    unplaced = _digest(tmp_path, _terms(hm_pos=[1000, 2000, None]), "b.parquet")
    assert unplaced.digest_status == DigestStatus.COMPUTED
    assert unplaced.scoring_digest != placed.scoring_digest
    chrom_left = _digest(tmp_path, _terms(hm_pos=[1000, 2000, None], hm_chr=["1", "2", None]), "c.parquet")
    assert chrom_left.scoring_digest == unplaced.scoring_digest


@pytest.mark.parametrize(
    ("frame", "status"),
    [
        (_terms(is_recessive=[False, True, False]), DigestStatus.MODEL_FLAGGED),
        (_terms(is_dominant=[True, False, False]), DigestStatus.MODEL_FLAGGED),
        (_terms(hm_chr=["1", "1", "X"], hm_pos=[1000, 1000, 3000], effect_allele=["A", "A", "G"]),
         DigestStatus.REPEATED_TERM),
        (_terms(hm_pos=[1000, 2000, None], rsID=["rs1", "rs2", None], hm_rsID=["rs1", "rs2", None]),
         DigestStatus.INVALID_TERM),
        (_terms().drop("effect_weight").with_columns(
            pl.lit(0.0).alias("dosage_0_weight"), pl.lit(0.1).alias("dosage_1_weight"),
            pl.lit(0.2).alias("dosage_2_weight")), DigestStatus.DOSAGE_WEIGHTS),
    ],
    ids=["recessive", "dominant", "repeated", "no_locus", "dosage_weights"],
)
def test_a_score_that_is_not_plain_additive_gets_no_digest(
    tmp_path: Path, frame: pl.DataFrame, status: DigestStatus
) -> None:
    result = _digest(tmp_path, frame)
    assert result.digest_status == status
    assert result.scoring_digest is None
    assert result.n_terms == frame.height


def _runtime(pgs_id: str, fingerprint: str) -> pl.LazyFrame:
    return pl.LazyFrame({
        "sample_id": ["anton", "livia"],
        "pgs_id": [pgs_id, pgs_id],
        "scoring_build": ["GRCh38", "GRCh38"],
        "score_profile_id": ["p", "p"],
        "scoring_fingerprint": [fingerprint, fingerprint],
    })


def test_fill_binds_the_digest_to_the_scored_file(tmp_path: Path) -> None:
    scores = tmp_path / "scores"
    scores.mkdir()
    path = scoring_parquet_path("PGS999901", scores, "GRCh38")
    _terms().write_parquet(path)
    fingerprint = current_scoring_fingerprints(tmp_path, ["PGS999901"])["PGS999901"]

    nothing = fill_scoring_digests(tmp_path, ["PGS999901", "PGS999902"], budget_minutes=0)
    assert nothing["n_computed"] == 0 and nothing["n_left"] == 1 and nothing["n_skipped"] == 1
    assert load_scoring_digests(tmp_path).is_empty()

    stats = fill_scoring_digests(tmp_path, ["PGS999901", "PGS999902"])
    assert (stats["n_computed"], stats["n_skipped"], stats["n_left"]) == (1, 1, 0)
    cache = load_scoring_digests(tmp_path)
    assert cache["scoring_file_fingerprint"].to_list() == [fingerprint]
    expected = _digest(tmp_path, _terms()).scoring_digest
    assert cache["scoring_digest"].to_list() == [expected]
    assert fill_scoring_digests(tmp_path, ["PGS999901"])["n_cached"] == 1

    attached = attach_scoring_digests(_runtime("PGS999901", fingerprint), tmp_path).collect()
    assert attached["scoring_digest"].to_list() == [expected, expected]
    assert attached["scoring_file_fingerprint"].to_list() == attached["scoring_fingerprint"].to_list()
    # A row scored from another version of the file gets no digest: it would describe a different file.
    stale = attach_scoring_digests(_runtime("PGS999901", "0" * 64), tmp_path).collect()
    assert stale["scoring_digest"].to_list() == [None, None]
    assert stale.height == 2


def test_an_empty_harmonized_rsid_does_not_hide_the_authors(tmp_path: Path) -> None:
    given = _digest(tmp_path, _terms(hm_pos=[1000, 2000, None]), "a.parquet")
    emptied = _digest(tmp_path, _terms(hm_pos=[1000, 2000, None], hm_rsID=["rs1", "rs2", ""]), "b.parquet")
    assert emptied.digest_status == DigestStatus.COMPUTED
    assert emptied.scoring_digest == given.scoring_digest


@pytest.mark.parametrize(
    "frame",
    [
        _terms(effect_weight=[0.1, None, 0.05]),
        _terms(effect_weight=[0.1, float("nan"), 0.05]),
        _terms(effect_allele=["A", "HLA-DRB1*15:01", "G"]),
        _terms(effect_allele=["A", None, "G"]),
    ],
    ids=["null_weight", "nan_weight", "hla_allele", "null_allele"],
)
def test_a_cell_the_format_refuses_withholds_the_digest(tmp_path: Path, frame: pl.DataFrame) -> None:
    """The format's refusal becomes a withheld row, never an exception that fails compaction."""
    result = _digest(tmp_path, frame)
    assert (result.digest_status, result.scoring_digest) == (DigestStatus.INVALID_TERM, None)


def test_a_weight_digests_by_value_not_by_spelling() -> None:
    """The parquet holds floats; a consumer digesting the file's text gets the same pin."""
    assert digest_columns is not None

    def pin(weights: list[object]) -> str:
        return digest_columns(
            pgs_id=["PGS999901"] * 3, source_build=["GRCh38"] * 3, rsid=["rs1", "rs2", "rs3"],
            chrom=["1", "2", "X"], start=[1000, 2000, 3000], effect_allele=["A", "C", "G"],
            other_allele=["G", "T", "A"], coefficient=weights,
        )

    assert pin([0.1, 1e-05, 0.12345678901234567890]) == pin(["0.10", "1e-05", "0.12345678901234567890"])
