"""Exercise the transient gzip lifecycle in two independent Python processes."""

import gzip
import multiprocessing
import sys
from pathlib import Path
from threading import Barrier
from types import FrameType

import polars as pl

from just_prs.scoring import _parse_gz_scoring_file, ensure_scoring_file, scoring_parquet_path


def _resolve_score(directory: Path, start: Barrier, worker: int) -> None:
    def count_parses(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is _parse_gz_scoring_file.__code__:
            (directory.parent / f"parse-{worker}").touch()

    start.wait(timeout=60)
    sys.setprofile(count_parses)
    try:
        path = ensure_scoring_file("PGS005029", directory)
    finally:
        sys.setprofile(None)
    assert path == scoring_parquet_path("PGS005029", directory)
    assert pl.read_parquet(path)["effect_weight"].to_list() == [0.25]


def test_concurrent_score_conversion(tmp_path: Path) -> None:
    scores = tmp_path / "scores"
    scores.mkdir()
    source = scores / "PGS005029_hmPOS_GRCh38.txt.gz"
    with gzip.open(source, "wt") as stream:
        stream.write("#pgs_id=PGS005029\nhm_chr\thm_pos\teffect_allele\teffect_weight\n1\t100\tT\t0.25\n")

    ctx = multiprocessing.get_context("spawn")
    start = ctx.Barrier(2)
    workers = [ctx.Process(target=_resolve_score, args=(scores, start, i)) for i in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert [worker.exitcode for worker in workers] == [0, 0]
    assert len(list(tmp_path.glob("parse-*"))) == 1
    assert list(scores.iterdir()) == [scoring_parquet_path("PGS005029", scores)]
