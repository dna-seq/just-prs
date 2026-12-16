"""Weight-mass coverage of a fully covered score is 1.0, not a hair above it, and equal evaluations have one order."""

import random

import polars as pl
import pytest

from just_prs.cleanup import best_performance_per_score
from just_prs.prs import compute_prs, compute_prs_duckdb


@pytest.mark.parametrize("compute", [compute_prs, compute_prs_duckdb])
def test_coverage_never_exceeds_one(compute: object) -> None:
    n = 400
    genotypes = pl.DataFrame({
        "chrom": ["1"] * n, "pos": list(range(1, n + 1)), "ref": ["A"] * n, "alt": ["G"] * n, "GT": ["1/1"] * n,
    }).lazy()
    coverages = []
    for seed in range(40):
        rng = random.Random(seed)
        scoring = pl.DataFrame({
            "chr_name": ["1"] * n, "chr_position": list(range(1, n + 1)), "effect_allele": ["G"] * n, "other_allele": ["A"] * n,
            "effect_weight": [rng.gauss(0, 0.1) for _ in range(n)],
        }).lazy()
        result = compute(  # type: ignore[operator]
            vcf_path="__unused__", genotypes_lf=genotypes, scoring_file=scoring,
            genome_build="GRCh38", sample_karyotype="unknown",
        )
        coverages.append(result.weight_mass_coverage)
    assert max(coverages) <= 1.0
    assert min(coverages) == pytest.approx(1.0)


def test_tied_evaluations_do_not_depend_on_row_order() -> None:
    rows = pl.DataFrame({
        "pgs_id": ["PGS000001"] * 4 + ["PGS000002"] * 2,
        "ppm_id": ["PPM000004", "PPM000002", "PPM000003", "PPM000001", "PPM000006", "PPM000005"],
        "n_individuals": [500, 500, 500, 100, None, None],
        "ancestry_broad": ["European", "European", "European", "European", None, None],
        "auroc_estimate": [0.6, 0.7, 0.8, 0.9, 0.5, 0.55],
    })
    picks = {
        tuple(best_performance_per_score(rows.sample(fraction=1.0, shuffle=True, seed=seed).lazy()).collect()["ppm_id"])
        for seed in range(30)
    }
    assert picks == {("PPM000002", "PPM000005")}
