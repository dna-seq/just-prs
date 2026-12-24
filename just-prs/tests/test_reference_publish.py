"""The reference curves are published only beside the matched-row manifests they were computed with (#17).

Scores are computed on a real, tiny .pgen panel (the fixture of test_reference_row_counts); the
checksums the collector compares are the ones the scorer wrote, never values typed here.
"""

import io
from pathlib import Path

import polars as pl
import pytest

from just_prs.io_utils import sha256_file
from just_prs.reference import MATCHED_ROWS_FILENAME, MATCHED_ROWS_VERSION, REFERENCE_SCORES_VERSION, compute_reference_prs_polars
from just_prs.reference_publish import (
    MATCHED_ROWS_INDEX_COLUMNS,
    MatchedRowsError,
    collect_matched_rows,
    matched_rows_repo_path,
    provenance_coverage,
    reference_commit_message,
)
from tests.test_reference_row_counts import _row, panel_dir  # noqa: F401  (fixture)

PANEL = "1000g"
GENERATOR = ("9.9.9", "abc123")


def _score_into_cache(cache: Path, panel: Path, pgs_id: str, rows: list[dict[str, object]]) -> pl.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    scoring = cache / f"{pgs_id}.parquet"
    pl.DataFrame(rows).with_columns(pl.col("hm_chr").cast(pl.Utf8), pl.col("hm_pos").cast(pl.Int64)).write_parquet(scoring)
    out = cache / "reference_scores" / PANEL / pgs_id
    out.mkdir(parents=True, exist_ok=True)
    return compute_reference_prs_polars(pgs_id=pgs_id, scoring_file=scoring, ref_dir=panel, out_dir=out, genome_build="GRCh38")


def _quality(*scores: pl.DataFrame) -> pl.DataFrame:
    columns = ["pgs_id", "matched_rows_version", "matched_rows_sha256", "scoring_source_sha256", "just_prs_commit"]
    return pl.concat([s.select(columns).head(1) for s in scores])


@pytest.fixture
def cache(tmp_path: Path, panel_dir: Path) -> tuple[Path, pl.DataFrame]:  # noqa: F811
    root = tmp_path / "cache"
    a = _score_into_cache(root, panel_dir, "PGS900001", [_row("1", 100, "A"), _row("1", 400, "G", 0.5)])
    b = _score_into_cache(root, panel_dir, "PGS900002", [_row("1", 200, "G", 2.0)])
    return root, _quality(a, b)


def test_index_names_each_manifest_as_scored(cache: tuple[Path, pl.DataFrame]) -> None:
    root, quality = cache
    index = collect_matched_rows(root, PANEL, quality, ["PGS900002", "PGS900001"])

    assert index["pgs_id"].to_list() == ["PGS900001", "PGS900002"]
    for row in index.iter_rows(named=True):
        path = root / "reference_scores" / PANEL / row["pgs_id"] / MATCHED_ROWS_FILENAME
        assert row["local_path"] == str(path)
        assert row["sha256"] == sha256_file(path)
        assert row["sha256"] == quality.filter(pl.col("pgs_id") == row["pgs_id"])["matched_rows_sha256"].item()
        assert row["n_rows"] == pl.read_parquet(path).height
        assert row["bytes"] == path.stat().st_size
        assert row["path_in_repo"] == matched_rows_repo_path(PANEL, row["pgs_id"])
        assert row["matched_rows_version"] == MATCHED_ROWS_VERSION


def test_a_curve_without_its_own_manifest_stops_the_publish(cache: tuple[Path, pl.DataFrame]) -> None:
    root, quality = cache
    # PGS900001's manifest is rewritten with a row fewer: it no longer hashes as its quality row says.
    path = root / "reference_scores" / PANEL / "PGS900001" / MATCHED_ROWS_FILENAME
    pl.read_parquet(path).head(1).write_parquet(path)
    # PGS900002's quality row predates the current manifest layout.
    stale = quality.with_columns(
        pl.when(pl.col("pgs_id") == "PGS900002").then(MATCHED_ROWS_VERSION - 1)
        .otherwise(pl.col("matched_rows_version")).cast(pl.Int32).alias("matched_rows_version")
    )

    with pytest.raises(MatchedRowsError) as raised:
        collect_matched_rows(root, PANEL, stale, ["PGS900001", "PGS900002", "PGS900003"])
    message = str(raised.value)
    assert message.startswith("3 of 3 published")
    assert "PGS900001: matched_rows.parquet hashes" in message
    assert f"PGS900002: manifest version {MATCHED_ROWS_VERSION - 1}" in message
    assert "PGS900003: no manifest checksum" in message


def test_a_quality_report_from_before_17_is_refused(cache: tuple[Path, pl.DataFrame]) -> None:
    root, quality = cache
    with pytest.raises(MatchedRowsError, match="predate #17"):
        collect_matched_rows(root, PANEL, quality.drop("matched_rows_sha256"), ["PGS900001"])


def test_one_commit_holds_curves_index_and_card_but_no_manifest(cache: tuple[Path, pl.DataFrame], tmp_path: Path) -> None:
    from just_prs.hf import reference_publication_files

    root, quality = cache
    index = collect_matched_rows(root, PANEL, quality, ["PGS900001", "PGS900002"])
    curves = tmp_path / "curves.parquet"
    pl.DataFrame({"pgs_id": ["PGS900001"]}).write_parquet(curves)
    quality_path = tmp_path / "quality.parquet"
    quality.write_parquet(quality_path)

    files = reference_publication_files(
        curves, PANEL, quality_report_path=quality_path, issue_report_path=tmp_path / "absent.parquet",
        matched_rows_index=index, generator=GENERATOR,
    )

    assert set(files) == {
        f"data/{PANEL}_distributions.parquet",
        f"data/{PANEL}_quality.parquet",
        f"data/{PANEL}_matched_rows_index.parquet",
        "README.md",
    }
    published = pl.read_parquet(io.BytesIO(files[f"data/{PANEL}_matched_rows_index.parquet"]))
    assert published.columns == list(MATCHED_ROWS_INDEX_COLUMNS)
    assert published.equals(index.select(list(MATCHED_ROWS_INDEX_COLUMNS)))
    card = files["README.md"].decode()
    assert card.startswith("---\nlicense: mit\n---\n")
    for named in ("scoring_source_sha256", "matched_rows_sha256", "sha256sum", "9.9.9", "abc123",
                  f"`REFERENCE_SCORES_VERSION`\n{REFERENCE_SCORES_VERSION}", f"version {MATCHED_ROWS_VERSION}"):
        assert named in card


def test_commit_message_names_both_versions(cache: tuple[Path, pl.DataFrame]) -> None:
    root, quality = cache
    index = collect_matched_rows(root, PANEL, quality, ["PGS900001", "PGS900002"])
    message = reference_commit_message(PANEL, index, GENERATOR)
    assert f"REFERENCE_SCORES_VERSION {REFERENCE_SCORES_VERSION}" in message
    assert f"matched-row manifests version {MATCHED_ROWS_VERSION} (2 scores)" in message
    assert "just-prs 9.9.9 commit abc123" in message


def test_provenance_coverage_counts_what_a_reader_cannot_check(cache: tuple[Path, pl.DataFrame]) -> None:
    from just_prs.reference import generator_identity

    _, quality = cache
    # Neither scoring file came from a download, so neither has a source checksum.
    quality = quality.with_columns(
        pl.when(pl.col("pgs_id") == "PGS900002").then(pl.lit("f" * 64)).otherwise(pl.col("scoring_source_sha256"))
        .alias("scoring_source_sha256"),
        pl.when(pl.col("pgs_id") == "PGS900002").then(pl.lit("abc-dirty")).otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("just_prs_commit"),
    )
    assert provenance_coverage(quality, ["PGS900001", "PGS900002", "PGS900009"]) == {
        "n_published": 2, "no_source_sha256": 1, "no_commit": 1, "dirty_commit": 1,
    }
    assert generator_identity()[1] is not None  # tests run from a checkout, which names its commit


def test_manifests_sit_a_thousand_ids_to_a_folder() -> None:
    assert matched_rows_repo_path(PANEL, "PGS003429") == "data/matched_rows/1000g/PGS003/PGS003429.parquet"
    assert matched_rows_repo_path(PANEL, "PGS019939") == "data/matched_rows/1000g/PGS019/PGS019939.parquet"
