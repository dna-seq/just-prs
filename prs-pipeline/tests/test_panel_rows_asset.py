"""The panel_rows asset (#24) on a tiny panel and cache, its blocking check, and the jobs that carry it."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from dagster import DagsterInstance, materialize

from just_prs.reference import reference_panel_dir
from prs_pipeline.assets import panel_rows
from prs_pipeline.checks import check_panel_rows_valid
from prs_pipeline.definitions import defs
from prs_pipeline.resources import CacheDirResource

zstd = pytest.importorskip("zstandard")

PANEL = [("1", 300, "C", "CT"), ("1", 300, "CT", "C"), ("2", 700, "A", "C")]


def test_asset_builds_the_table_and_the_check_passes(tmp_path: Path) -> None:
    ref_dir = reference_panel_dir(tmp_path, panel="1000g")
    ref_dir.mkdir(parents=True)
    pvar = "#CHROM\tPOS\tID\tREF\tALT\n" + "".join(f"{c}\t{p}\t{c}:{p}:{r}:{a}\t{r}\t{a}\n" for c, p, r, a in PANEL)
    (ref_dir / "GRCh38_tiny_ALL.pvar.zst").write_bytes(zstd.ZstdCompressor().compress(pvar.encode()))
    (tmp_path / "scores").mkdir()
    pl.DataFrame(
        [("1", 300, "CT", "C"), ("2", 700, "A", "C"), ("2", 700, "A", "GG"), ("3", 9, "A", "C")],
        schema={"hm_chr": pl.Utf8, "hm_pos": pl.Int64, "effect_allele": pl.Utf8, "other_allele": pl.Utf8}, orient="row",
    ).with_columns(pl.lit(1.0).alias("effect_weight")).write_parquet(tmp_path / "scores" / "PGS000001_hmPOS_GRCh38.parquet")
    resource = CacheDirResource(cache_dir=str(tmp_path))
    result = materialize([panel_rows], resources={"cache_dir_resource": resource}, instance=DagsterInstance.ephemeral())
    assert result.success
    out = tmp_path / "percentiles" / "panel_rows.parquet"
    assert result.output_for_node("panel_rows") == out
    # 1:300 holds the pair both ways (the lowest REF is the row's); 2:700 A/C is told by its place, 3:9 by its absence.
    assert set(pl.read_parquet(out).select("chrom", "pos", "effect_allele", "other_allele", "ref", "matched").rows()) == {
        ("1", 300, "CT", "C", "C", True), ("2", 700, "A", "GG", None, False),
    }
    metadata = {k: v.value for k, v in result.asset_materializations_for_node("panel_rows")[0].metadata.items()}
    assert {k: metadata[k] for k in ("n_total", "n_ok", "n_failed", "n_row_keys", "n_with_ref", "n_unmatched")} == {
        "n_total": 1, "n_ok": 1, "n_failed": 0, "n_row_keys": 3, "n_with_ref": 1, "n_unmatched": 1,
    }
    assert check_panel_rows_valid(cache_dir_resource=resource).passed
    good = pl.read_parquet(out)
    for bad in (
        pl.concat([good, good.head(1)]),
        good.with_columns(pl.lit(True).alias("matched")),
        good.filter("matched"),
        good.drop("has_other"),
        good.with_columns(pl.lit(True).alias("counted_snv")),
    ):
        bad.write_parquet(out)
        assert not check_panel_rows_valid(cache_dir_resource=resource).passed


@pytest.mark.parametrize("job", ["score_and_push", "reference_allele_pipeline", "full_pipeline"])
def test_every_job_that_publishes_flips_publishes_the_rows(job: str) -> None:
    nodes = set(defs.resolve_job_def(job).graph.node_dict)
    assert {"strand_flips", "hf_strand_flips", "panel_rows", "hf_panel_rows"} <= nodes
