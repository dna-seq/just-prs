"""A scoring file's formula is read from the file, and an approximated one says so (#23).

Real PGS Catalog files: PGS000021 (diplotype rows), PGS000024 (interaction
rows), PGS000152 ("Odds Ratio over expected risk" weights), PGS002246
(effect_weight next to per-dosage weights), PGS000318 (two recessive rows,
the #23 report's example), PGS000006 (plain additive). The synthetic one-site
scores are the #23 reporter's reproduction.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from just_prs import PRSCatalog, ScoringContract
from just_prs.enrich import enrich_prs_result
from just_prs.karyotype import Karyotype
from just_prs.models import PRSResult
from just_prs.prs import (
    FormulaStatus,
    ScoringModelFlag,
    _resolve_scoring,
    _scoring_formula,
    compute_prs,
    compute_prs_duckdb,
)
from just_prs.reference import with_formula_columns
from just_prs.scoring import ensure_scoring_file, resolve_cache_dir

CASES = {
    "PGS000006": set(),
    "PGS000021": {ScoringModelFlag.DIPLOTYPE, ScoringModelFlag.HAPLOTYPE},
    "PGS000024": {ScoringModelFlag.INTERACTION, ScoringModelFlag.HAPLOTYPE},
    "PGS000152": {ScoringModelFlag.RATIO_WEIGHTS},
    "PGS000318": {ScoringModelFlag.RECESSIVE},
    "PGS002246": {ScoringModelFlag.DOSAGE_WEIGHTS_IGNORED},
}
ENGINES = ("polars", "duckdb")


def _truthy(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Utf8).str.to_lowercase().is_in(["true", "1"]).fill_null(False)


@pytest.mark.parametrize(("pgs_id", "expected"), CASES.items())
def test_formula_matches_the_scoring_file(pgs_id: str, expected: set[ScoringModelFlag]) -> None:
    cache = resolve_cache_dir() / "scores"
    try:
        scoring_lf = _resolve_scoring(pgs_id, "GRCh38", cache)
    except Exception as exc:  # offline and not cached
        pytest.skip(f"{pgs_id} unavailable: {exc}")
    formula = _scoring_formula(pgs_id, scoring_lf, "GRCh38", cache, pgs_id)
    assert set(formula.flags) == {str(f) for f in expected}
    if not expected:
        assert formula.status == FormulaStatus.EXACT
        assert formula.unsupported_terms == 0
        return
    assert formula.status == FormulaStatus.APPROXIMATED
    # Ground truth from the file itself: the rows its flagged is_* columns mark, or
    # every row for a flag that covers the whole file.
    frame = scoring_lf.collect()
    if expected & {ScoringModelFlag.RATIO_WEIGHTS, ScoringModelFlag.DOSAGE_WEIGHTS_IGNORED}:
        assert formula.unsupported_terms == frame.height
    else:
        columns = [f"is_{f.value}" for f in expected]
        marked = frame.select(pl.any_horizontal(_truthy(c) for c in columns).sum()).item()
        assert formula.unsupported_terms == marked > 0


def _one_site_score(tmp_path: Path, header: str, row: str, *, freq: bool = True) -> Path:
    import gzip

    score = tmp_path / f"{header.split()[0]}_{freq}.txt.gz"
    extra_h, extra_r = ("\tallelefrequency_effect", "\t0.3") if freq else ("", "")
    with gzip.open(score, "wt") as f:
        f.write(
            "#pgs_id=PGS999999\n#genome_build=GRCh38\n#weight_type=beta\n"
            f"chr_name\tchr_position\teffect_allele\tother_allele\t{header}{extra_h}\n"
            f"1\t100\tG\tA\t{row}{extra_r}\n"
        )
    return score


def _score_genotype(engine: str, tmp_path: Path, score: Path, gt: str, contract: ScoringContract) -> PRSResult:
    genotypes = pl.DataFrame({"chrom": ["1"], "pos": [100], "ref": ["A"], "alt": ["G"], "GT": [gt]})
    kwargs = dict(
        pgs_id="PGS999999", cache_dir=tmp_path, genotype_input_mode="all_sites", sample_build="GRCh38",
        sample_karyotype=Karyotype.XX, scoring_contract=contract,
    )
    if engine == "polars":
        return compute_prs(tmp_path / "unused.vcf", score, genotypes_lf=genotypes.lazy(), **kwargs)
    parquet = tmp_path / f"g_{gt.replace('/', '')}.parquet"
    genotypes.write_parquet(parquet)
    return compute_prs_duckdb(tmp_path / "unused.vcf", score, genotypes_parquet=parquet, **kwargs)


@pytest.mark.parametrize("engine", ENGINES)
def test_recessive_row_is_labelled_approximated(engine: str, tmp_path: Path) -> None:
    """The #23 repro: a recessive row is still summed additively, and the result now says so."""
    score = _one_site_score(tmp_path, "effect_weight\tis_recessive", "0.5\tTrue")
    for gt, additive in (("0/0", 0.0), ("0/1", 0.5), ("1/1", 1.0)):
        default = _score_genotype(engine, tmp_path, score, gt, ScoringContract.DEFAULT)
        assert default.score == pytest.approx(additive)
        assert default.model_flags == ["recessive"]
        assert default.formula_status == FormulaStatus.APPROXIMATED
        assert default.formula_unsupported_terms == 1
        # The default keeps its statistics of the additive sum it computed...
        assert default.theoretical_mean is not None

        strict = _score_genotype(engine, tmp_path, score, gt, ScoringContract.STRICT)
        assert strict.score == pytest.approx(additive)
        assert strict.formula_status == FormulaStatus.APPROXIMATED
        # ...strict claims no scale for a formula it did not compute.
        assert strict.theoretical_mean is None
        assert strict.percentile is None
        assert strict.z_score is None


@pytest.mark.parametrize("engine", ENGINES)
def test_exact_formulas_keep_their_statistics_under_strict(engine: str, tmp_path: Path) -> None:
    """Control: a plain additive row is exact and keeps strict statistics; per-dosage weights score exactly."""
    additive = _one_site_score(tmp_path, "effect_weight", "0.5")
    strict = _score_genotype(engine, tmp_path, additive, "0/1", ScoringContract.STRICT)
    assert strict.formula_status == FormulaStatus.EXACT
    assert strict.formula_unsupported_terms == 0
    assert strict.theoretical_mean is not None and strict.percentile is not None

    dosage = _one_site_score(tmp_path, "dosage_0_weight\tdosage_1_weight\tdosage_2_weight", "-0.1\t0.2\t0.9", freq=False)
    for gt, expected in (("0/0", -0.1), ("0/1", 0.2), ("1/1", 0.9)):
        result = _score_genotype(engine, tmp_path, dosage, gt, ScoringContract.STRICT)
        assert result.score == pytest.approx(expected)
        assert result.formula_status == FormulaStatus.EXACT


def test_strict_approximated_score_gets_no_reference_percentile(tmp_path: Path) -> None:
    """Enrichment places a strict approximated score on no curve, and says why."""
    catalog = PRSCatalog(cache_dir=resolve_cache_dir())
    base = dict(
        pgs_id="PGS000318", score=0.1, variants_matched=10, variants_total=10, match_rate=1.0,
        weight_mass_coverage=1.0, model_flags=["recessive"], formula_unsupported_terms=2,
    )
    best = catalog.best_performance().collect()
    exact = enrich_prs_result(
        PRSResult(**base, scoring_contract="strict", formula_status="exact"), catalog, best
    )
    approximated = enrich_prs_result(
        PRSResult(**base, scoring_contract="strict", formula_status="approximated"), catalog, best
    )
    if exact.percentile is None:
        pytest.skip("no reference curve for PGS000318 in this cache")
    assert approximated.percentile is None
    assert approximated.z_score is None
    assert approximated.percentile_method == "strict_unsupported_formula"
    assert approximated.percentile_reliable is False
    assert "recessive" in approximated.percentile_caveat


def test_quality_rows_carry_the_formula(tmp_path: Path) -> None:
    """Reference quality rows name each curve's formula, from the scoring file alone."""
    cache = resolve_cache_dir()
    ids = ["PGS000006", "PGS000318"]
    try:
        for pgs_id in ids:
            ensure_scoring_file(pgs_id, cache_dir=cache / "scores", genome_build="GRCh38")
    except Exception as exc:  # offline and not cached
        pytest.skip(f"scoring files unavailable: {exc}")
    quality = pl.DataFrame({"pgs_id": ids + ["PGS999998"]})
    out = with_formula_columns(quality, cache, "GRCh38").sort("pgs_id")
    rows = {r["pgs_id"]: r for r in out.iter_rows(named=True)}
    assert rows["PGS000006"]["formula_status"] == "exact"
    assert rows["PGS000006"]["formula_unsupported_terms"] == 0
    assert rows["PGS000318"]["formula_status"] == "approximated"
    assert rows["PGS000318"]["formula_flags"] == "recessive"
    assert rows["PGS000318"]["formula_unsupported_terms"] == 2
    # No scoring file at hand: unknown, never assumed exact.
    assert rows["PGS999998"]["formula_status"] is None
