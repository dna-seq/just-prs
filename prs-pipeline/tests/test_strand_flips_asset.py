"""The strand_flips asset (#16) on a tiny panel and cache, and its blocking check.

The asset is materialized alone, in process, on temporary files (Dagster's ``materialize``);
the check is invoked directly. Nothing touches the real cache and nothing is uploaded.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from dagster import DagsterInstance, materialize

from just_prs.reference import reference_panel_dir
from prs_pipeline.assets import strand_flips
from prs_pipeline.checks import check_strand_flips_valid
from prs_pipeline.resources import CacheDirResource

zstd = pytest.importorskip("zstandard")

PANEL = [("8", 2362286, "C", "T"), ("1", 500, "C", "G"), ("2", 700, "A", "C")]


def _cache(tmp_path: Path) -> Path:
    cache = tmp_path / "cache"
    ref_dir = reference_panel_dir(cache, panel="1000g")
    ref_dir.mkdir(parents=True)
    pvar = "#CHROM\tPOS\tID\tREF\tALT\n" + "".join(f"{c}\t{p}\t{c}:{p}:{r}:{a}\t{r}\t{a}\n" for c, p, r, a in PANEL)
    (ref_dir / "GRCh38_tiny_ALL.pvar.zst").write_bytes(zstd.ZstdCompressor().compress(pvar.encode()))
    scores = cache / "scores"
    scores.mkdir()
    for pgs_id, rows in {
        "PGS000001": [("8", 2362286, "G", None), ("1", 500, "G", None)],
        "PGS000002": [("2", 700, "T", "G"), ("2", 700, "C", "A")],
    }.items():
        pl.DataFrame(
            rows, schema={"hm_chr": pl.Utf8, "hm_pos": pl.Int64, "effect_allele": pl.Utf8, "other_allele": pl.Utf8},
            orient="row",
        ).with_columns(pl.lit(1.0).alias("effect_weight")).write_parquet(scores / f"{pgs_id}_hmPOS_GRCh38.parquet")
    return cache


def test_asset_builds_the_table_and_the_check_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prs_pipeline.assets.list_all_pgs_ids", lambda: ["PGS000001", "PGS000002", "PGS000003"])
    monkeypatch.setenv("PRS_PIPELINE_PROGRESS_EVERY", "1")
    cache = _cache(tmp_path)
    resource = CacheDirResource(cache_dir=str(cache))
    result = materialize(
        [strand_flips], resources={"cache_dir_resource": resource}, instance=DagsterInstance.ephemeral(),
    )
    assert result.success
    out = cache / "percentiles" / "strand_flips.parquet"
    assert result.output_for_node("strand_flips") == out
    table = pl.read_parquet(out)
    assert set(table.select("pgs_id", "effect_allele", "flipped_effect_allele", "flipped_other_allele").rows()) == {
        ("PGS000001", "G", "C", None),
        ("PGS000002", "T", "A", "C"),
    }
    metadata = {k: v.value for k, v in result.asset_materializations_for_node("strand_flips")[0].metadata.items()}
    assert {k: metadata[k] for k in ("n_total", "n_ok", "n_failed", "n_flips", "n_scores_with_flips")} == {
        "n_total": 2, "n_ok": 2, "n_failed": 0, "n_flips": 2, "n_scores_with_flips": 2,
    }
    assert metadata["n_catalog_total"] == 3
    assert check_strand_flips_valid(cache_dir_resource=resource).passed


@pytest.mark.parametrize("damage", ["duplicate", "not_complement", "palindromic", "multi_base"])
def test_check_blocks_a_damaged_table(tmp_path: Path, damage: str) -> None:
    path = tmp_path / "percentiles" / "strand_flips.parquet"
    path.parent.mkdir(parents=True)
    good = pl.DataFrame({
        "pgs_id": ["PGS1", "PGS1"], "chrom": ["8", "2"], "pos": [2362286, 700],
        "effect_allele": ["G", "T"], "other_allele": [None, "G"],
        "flipped_effect_allele": ["C", "A"], "flipped_other_allele": [None, "C"],
    }, schema_overrides={"other_allele": pl.Utf8, "flipped_other_allele": pl.Utf8})
    resource = CacheDirResource(cache_dir=str(tmp_path))
    good.write_parquet(path)
    assert check_strand_flips_valid(cache_dir_resource=resource).passed
    bad = {
        "duplicate": pl.concat([good, good.head(1)]),
        "not_complement": good.with_columns(pl.lit("T").alias("flipped_effect_allele")),
        "palindromic": good.with_columns(pl.lit("A").alias("other_allele"), pl.lit("T").alias("flipped_other_allele")),
        "multi_base": good.with_columns(pl.lit("GA").alias("other_allele")),
    }[damage]
    bad.write_parquet(path)
    assert not check_strand_flips_valid(cache_dir_resource=resource).passed
