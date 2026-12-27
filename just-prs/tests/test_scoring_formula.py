"""A scoring file's formula is read from the file, and the engines compute it or say they do not (#23).

Dominant and recessive rows are computed as PLINK2 ``--score`` computes them,
``min(dose, 1)`` and ``max(dose - 1, 0)``; every other non-additive model is
summed additively and labelled approximated. Real PGS Catalog files: PGS000021
(diplotype rows), PGS000024 (interaction rows), PGS000152 ("Odds Ratio over
expected risk" weights), PGS002246 (effect_weight next to per-dosage weights),
PGS000318 (two recessive rows, the #23 report's example), PGS000006 (plain
additive). The synthetic one-site scores are the #23 reporter's reproduction;
their expected doses are counted from the genotype, never from the code.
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
    APPROXIMATED_FLAGS,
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
    # Recessive HLA haplotypes: a haplotype's dose is no SNV dose, so not modelled.
    "PGS004700": {ScoringModelFlag.RECESSIVE, ScoringModelFlag.HAPLOTYPE},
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
    frame = scoring_lf.collect()
    # Ground truth from the file itself: rows marked dominant xor recessive are modelled.
    dom = _truthy("is_dominant") if "is_dominant" in frame.columns else pl.lit(False)
    rec = _truthy("is_recessive") if "is_recessive" in frame.columns else pl.lit(False)
    other = pl.any_horizontal(
        [pl.lit(False)] + [_truthy(c) for c in ("is_interaction", "is_haplotype", "is_diplotype") if c in frame.columns]
    )
    assert formula.modelled_terms == frame.select(((dom ^ rec) & ~other).sum()).item()
    if pgs_id == "PGS004700":
        assert formula.modelled_terms == 0
        from just_prs.sample_scores.fingerprints import _models_formula
        from just_prs.scoring import scoring_parquet_path

        assert not _models_formula(scoring_parquet_path(pgs_id, cache, "GRCh38"))
    unsupported_flags = expected & APPROXIMATED_FLAGS
    if not unsupported_flags:
        assert formula.status == FormulaStatus.EXACT
        assert formula.unsupported_terms == 0
        return
    assert formula.status == FormulaStatus.APPROXIMATED
    # The rows its unsupported is_* columns mark, or every row for a flag that covers the whole file.
    if unsupported_flags & {ScoringModelFlag.RATIO_WEIGHTS, ScoringModelFlag.DOSAGE_WEIGHTS_IGNORED}:
        assert formula.unsupported_terms == frame.height
    else:
        columns = [f"is_{f.value}" for f in unsupported_flags]
        marked = frame.select(pl.any_horizontal(_truthy(c) for c in columns).sum()).item()
        assert formula.unsupported_terms == marked > 0


def test_pgs000318_recessive_rows_are_modelled() -> None:
    """The #23 report's file: its two recessive rows are computed, so the score is exact."""
    cache = resolve_cache_dir() / "scores"
    try:
        scoring_lf = _resolve_scoring("PGS000318", "GRCh38", cache)
    except Exception as exc:  # offline and not cached
        pytest.skip(f"PGS000318 unavailable: {exc}")
    formula = _scoring_formula("PGS000318", scoring_lf, "GRCh38", cache, "PGS000318")
    assert formula.status == FormulaStatus.EXACT
    assert formula.modelled_terms == 2


FREQ = 0.3


def _one_site_score(
    tmp_path: Path, header: str, row: str, *, freq: bool = True, chrom: str = "1", pos: int = 100,
    reference: str | None = None,
) -> Path:
    import gzip

    score = tmp_path / f"{header.split()[0]}_{freq}_{chrom}_{reference}_{abs(hash(row))}.txt.gz"
    extra_h, extra_r = (f"\tallelefrequency_effect", f"\t{FREQ}") if freq else ("", "")
    if reference is not None:
        extra_h, extra_r = f"{extra_h}\treference_allele", f"{extra_r}\t{reference}"
    with gzip.open(score, "wt") as f:
        f.write(
            "#pgs_id=PGS999999\n#genome_build=GRCh38\n#weight_type=beta\n"
            f"chr_name\tchr_position\teffect_allele\tother_allele\t{header}{extra_h}\n"
            f"{chrom}\t{pos}\tG\tA\t{row}{extra_r}\n"
        )
    return score


def _score_genotype(
    engine: str, tmp_path: Path, score: Path, gt: str | None, contract: ScoringContract, *,
    chrom: str = "1", pos: int = 100, karyotype: Karyotype = Karyotype.XX, mode: str = "all_sites",
    maf_fill: bool = False,
) -> PRSResult:
    # gt None: the sample has no record at the site (an unrelated record keeps the file non-empty).
    if gt is None:
        genotypes = pl.DataFrame({"chrom": ["2"], "pos": [5], "ref": ["C"], "alt": ["T"], "GT": ["0/1"]})
    else:
        genotypes = pl.DataFrame({"chrom": [chrom], "pos": [pos], "ref": ["A"], "alt": ["G"], "GT": [gt]})
    kwargs = dict(
        pgs_id="PGS999999", cache_dir=tmp_path, genotype_input_mode=mode, sample_build="GRCh38",
        sample_karyotype=karyotype, scoring_contract=contract, maf_fill=maf_fill,
    )
    if engine == "polars":
        return compute_prs(tmp_path / "unused.vcf", score, genotypes_lf=genotypes.lazy(), **kwargs)
    parquet = tmp_path / f"g_{chrom}_{(gt or 'absent').replace('/', '')}.parquet"
    genotypes.write_parquet(parquet)
    return compute_prs_duckdb(tmp_path / "unused.vcf", score, genotypes_parquet=parquet, **kwargs)


# Effect-allele copies in each genotype, and each formula's dose of them (PLINK2 --score).
COPIES = {"0/0": 0, "0/1": 1, "1/1": 2}
FORMULAS = {
    "is_recessive": (lambda d: max(d - 1, 0), FREQ**2),
    "is_dominant": (lambda d: min(d, 1), 1 - (1 - FREQ) ** 2),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("column", FORMULAS)
def test_dominant_and_recessive_rows_are_computed(engine: str, column: str, tmp_path: Path) -> None:
    """The #23 repro: a recessive row with weight 0.5 scores 0 / 0 / 0.5 for 0/0, 0/1, 1/1, not 0 / 0.5 / 1."""
    formula, p_counted = FORMULAS[column]
    weight = 0.5
    score = _one_site_score(tmp_path, f"effect_weight\t{column}", f"{weight}\tTrue")
    for gt, copies in COPIES.items():
        for contract in (ScoringContract.DEFAULT, ScoringContract.STRICT):
            result = _score_genotype(engine, tmp_path, score, gt, contract)
            assert result.score == pytest.approx(weight * formula(copies))
            assert result.model_flags == [column.removeprefix("is_")]
            assert result.formula_status == FormulaStatus.EXACT
            assert result.formula_unsupported_terms == 0
            assert result.formula_terms_modelled == 1
            assert result.variants_matched == 1
            # Bernoulli dose under Hardy-Weinberg: P(counted) = f^2 recessive, 1 - (1 - f)^2 dominant.
            assert result.theoretical_mean == pytest.approx(weight * p_counted)
            assert result.theoretical_std == pytest.approx(weight * (p_counted * (1 - p_counted)) ** 0.5)
            # Strict keeps its scale now that the formula is the file's own.
            assert result.percentile is not None


@pytest.mark.parametrize("engine", ENGINES)
def test_row_marked_dominant_and_recessive_stays_approximated(engine: str, tmp_path: Path) -> None:
    """A row marked both has no defined formula: summed additively, labelled approximated."""
    score = _one_site_score(tmp_path, "effect_weight\tis_dominant\tis_recessive", "0.5\tTrue\tTrue")
    for gt, copies in COPIES.items():
        default = _score_genotype(engine, tmp_path, score, gt, ScoringContract.DEFAULT)
        assert default.score == pytest.approx(0.5 * copies)
        assert default.formula_status == FormulaStatus.APPROXIMATED
        assert default.formula_unsupported_terms == 1
        assert default.formula_terms_modelled == 0
        strict = _score_genotype(engine, tmp_path, score, gt, ScoringContract.STRICT)
        assert strict.theoretical_mean is None and strict.percentile is None


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("column", FORMULAS)
def test_restored_and_frequency_filled_rows_take_the_formula(engine: str, column: str, tmp_path: Path) -> None:
    """An absent row: hom-ref restored from the file's REF, or filled with the formula's expected dose."""
    formula, p_counted = FORMULAS[column]
    # Effect allele G is the reference: an absent locus carries two copies of it.
    ref_is_effect = _one_site_score(tmp_path, f"effect_weight\t{column}", "1.0\tTrue", reference="G")
    result = _score_genotype(engine, tmp_path, ref_is_effect, None, ScoringContract.DEFAULT, mode="variant_only")
    assert result.variants_assumed_hom_ref == 1
    assert result.score == pytest.approx(formula(2))
    # No REF known: maf_fill gives the formula's expected dose, P(counted), not 2f.
    unknown = _one_site_score(tmp_path, f"effect_weight\t{column}", "1.0\tTrue")
    filled = _score_genotype(
        engine, tmp_path, unknown, None, ScoringContract.DEFAULT, mode="variant_only", maf_fill=True,
    )
    assert filled.variants_maf_filled == 1
    assert filled.score == pytest.approx(p_counted)
    # A filled term adds its expected dose to the mean and no variance.
    assert filled.theoretical_mean == pytest.approx(p_counted)


@pytest.mark.parametrize("engine", ENGINES)
def test_formula_row_on_a_mans_x_is_not_scored(engine: str, tmp_path: Path) -> None:
    """A man's non-PAR X has one copy, where dominant and recessive are undefined (PLINK2 refuses them)."""
    pos = 50_000_000
    score = _one_site_score(tmp_path, "effect_weight\tis_recessive", "1.0\tTrue", chrom="X", pos=pos, reference="A")
    called = _score_genotype(engine, tmp_path, score, "1", ScoringContract.DEFAULT, chrom="X", pos=pos, karyotype=Karyotype.XY)
    assert called.score == 0.0
    assert called.variants_matched == 0
    assert called.variants_ploidy_conflict == 1
    absent = _score_genotype(
        engine, tmp_path, score, None, ScoringContract.DEFAULT, karyotype=Karyotype.XY, mode="variant_only",
    )
    assert absent.score == 0.0
    assert absent.variants_assumed_hom_ref == 0
    assert absent.variants_unscorable_absent == 1
    # A woman's X is diploid: the row is computed.
    woman = _score_genotype(engine, tmp_path, score, "1/1", ScoringContract.DEFAULT, chrom="X", pos=pos, karyotype=Karyotype.XX)
    assert woman.score == pytest.approx(1.0)


def test_contributions_sum_to_the_engine_score(tmp_path: Path) -> None:
    """Per-variant contributions carry the formula's dose, so they still sum to the score."""
    from just_prs.contributions import extract_prs_contributions

    import gzip

    score = tmp_path / "mixed.txt.gz"
    with gzip.open(score, "wt") as f:
        f.write(
            "#pgs_id=PGS999999\n#genome_build=GRCh38\n"
            "chr_name\tchr_position\teffect_allele\tother_allele\teffect_weight\tis_dominant\tis_recessive\n"
            "1\t100\tG\tA\t0.5\tFalse\tTrue\n"
            "1\t200\tG\tA\t0.25\tTrue\tFalse\n"
            "1\t300\tG\tA\t0.125\tFalse\tFalse\n"
        )
    genotypes = pl.DataFrame({
        "chrom": ["1", "1", "1"], "pos": [100, 200, 300], "ref": ["A"] * 3, "alt": ["G"] * 3,
        "GT": ["0/1", "1/1", "1/1"],
    })
    parquet = tmp_path / "g.parquet"
    genotypes.write_parquet(parquet)
    kwargs = dict(pgs_id="PGS999999", cache_dir=tmp_path, genotype_input_mode="all_sites",
                  sample_build="GRCh38", sample_karyotype=Karyotype.XX)
    engine = compute_prs_duckdb(tmp_path / "unused.vcf", score, genotypes_parquet=parquet, **kwargs)
    contrib = extract_prs_contributions(tmp_path / "unused.vcf", score, genotypes_parquet=parquet, **kwargs)
    # recessive 0/1 -> 0, dominant 1/1 -> 1, additive 1/1 -> 2
    expected = 0.5 * 0 + 0.25 * 1 + 0.125 * 2
    assert engine.score == pytest.approx(expected)
    assert contrib.score == pytest.approx(expected)
    table = pl.read_parquet(contrib.output_path)
    doses = dict(zip(table.sort("pos")["pos"].to_list(), table.sort("pos")["dosage"].to_list(), strict=True))
    assert doses == {100: 0, 200: 1, 300: 2}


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
    # A curve scored before #23 (no formula_terms_modelled) summed its recessive rows.
    assert rows["PGS000318"]["formula_status"] == "approximated"
    assert rows["PGS000318"]["formula_flags"] == "recessive"
    assert rows["PGS000318"]["formula_unsupported_terms"] == 2
    # No scoring file at hand: unknown, never assumed exact.
    assert rows["PGS999998"]["formula_status"] is None
    # A curve that modelled them is the file's own score.
    rescored = with_formula_columns(
        quality.with_columns(pl.lit(2, dtype=pl.Int32).alias("formula_terms_modelled")), cache, "GRCh38",
    )
    row = rescored.filter(pl.col("pgs_id") == "PGS000318").row(0, named=True)
    assert row["formula_status"] == "exact"
    assert row["formula_unsupported_terms"] == 0


def test_strict_modelled_score_is_not_placed_on_an_additive_era_curve() -> None:
    """A curve scored before #23 summed the recessive rows: strict places no modelled score on it."""
    catalog = PRSCatalog(cache_dir=resolve_cache_dir())
    base = dict(
        pgs_id="PGS000318", score=0.1, variants_matched=10, variants_total=10, match_rate=1.0,
        weight_mass_coverage=1.0, model_flags=["recessive"], formula_status="exact", formula_unsupported_terms=0,
    )
    best = catalog.best_performance().collect()
    additive = enrich_prs_result(PRSResult(**base, scoring_contract="strict"), catalog, best)
    if additive.percentile is None:
        pytest.skip("no reference curve for PGS000318 in this cache")
    if catalog.reference_curve_models_formula("PGS000318"):
        pytest.skip("this cache's PGS000318 curve already models its recessive rows")
    modelled = enrich_prs_result(
        PRSResult(**base, scoring_contract="strict", formula_terms_modelled=2), catalog, best
    )
    assert modelled.percentile is None
    assert modelled.percentile_method == "strict_unsupported_formula"
    assert "additively" in modelled.percentile_caveat
    # The default still places it, and says the curve differs.
    default = enrich_prs_result(PRSResult(**base, formula_terms_modelled=2), catalog, best)
    assert default.percentile is not None
    assert "additively" in default.percentile_caveat


@pytest.mark.parametrize("engine", ENGINES)
def test_strict_callable_reference_takes_the_formula(engine: str, tmp_path: Path) -> None:
    """Strict: an absent row inside the callable set, REF = effect allele, is two copies, so recessive gives 1."""
    score = _one_site_score(tmp_path, "effect_weight\tis_recessive", "1.0\tTrue", reference="G")
    callable_positions = pl.DataFrame({"chrom": ["1"], "pos": [100]})
    genotypes = pl.DataFrame({"chrom": ["2"], "pos": [5], "ref": ["C"], "alt": ["T"], "GT": ["0/1"]})
    kwargs = dict(
        pgs_id="PGS999999", cache_dir=tmp_path, genotype_input_mode="variant_only", sample_build="GRCh38",
        sample_karyotype=Karyotype.XX, scoring_contract=ScoringContract.STRICT,
        reference_restoration=callable_positions,
    )
    if engine == "polars":
        result = compute_prs(tmp_path / "unused.vcf", score, genotypes_lf=genotypes.lazy(), **kwargs)
    else:
        parquet = tmp_path / "g_strict.parquet"
        genotypes.write_parquet(parquet)
        result = compute_prs_duckdb(tmp_path / "unused.vcf", score, genotypes_parquet=parquet, **kwargs)
    assert result.variants_callable_reference == 1
    assert result.score == pytest.approx(1.0)
