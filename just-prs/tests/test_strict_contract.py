"""The strict scoring contract (``ScoringContract.STRICT``), both engines.

just-dna-format's module contract (just-dna-compiler ``docs/CONSUMING.md``):
"Report a missing genotype as missing. An absent call in a variant-only file
gives no dosage without evidence of callability and a known reference. Never
impute from a training frequency." Policy: AGENTS.md, "Strict scoring contract";
plan: docs/module-consumer-plan.md A1-A3.

The scoring rows are real PGS000030 / PGS001108 rows (positions, alleles,
weights). The files carry no ``reference_allele``, so each test states the one it
needs, and the genotype frames are small hand-made records at those positions.
The DEFAULT pin scores the anton genome (Zenodo 18370498) when it is cached.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from just_prs import PRSCatalog, ScoringContract
from just_prs.array_scoring import compute_array_prs
from just_prs.chip_coverage import Chip
from just_prs.enrich import enrich_prs_result
from just_prs.karyotype import Karyotype
from just_prs.models import PRSResult
from just_prs.prs import compute_prs, compute_prs_batch, compute_prs_duckdb
from just_prs.scoring import ensure_scoring_file, resolve_cache_dir
from just_prs.strand import empty_strand_flips

STRICT = ScoringContract.STRICT
ENGINES = ("polars", "duckdb")


def _real_rows(pgs_id: str) -> pl.DataFrame:
    """Single-base rows of a real harmonized GRCh38 scoring file (fetched once into the cache)."""
    path = ensure_scoring_file(pgs_id, resolve_cache_dir() / "scores", "GRCh38")
    frame = pl.read_parquet(path)
    # The author's other allele when given, else the Catalog's inferred one.
    other = pl.col("hm_inferOtherAllele")
    if "other_allele" in frame.columns:
        other = pl.coalesce(pl.col("other_allele"), other)
    return (
        frame.with_columns(other.alias("_other"))
        .filter(
            (pl.col("effect_allele").str.len_chars() == 1)
            & (pl.col("_other").str.len_chars() == 1)
            & pl.col("hm_pos").is_not_null()
        )
        .select(
            pl.col("hm_chr").alias("chr_name"),
            pl.col("hm_pos").alias("chr_position"),
            "effect_allele",
            pl.col("_other").alias("other_allele"),
            "effect_weight",
        )
    )


@pytest.fixture(scope="module")
def pgs30() -> pl.DataFrame:
    return _real_rows("PGS000030")


def _autosomal(rows: pl.DataFrame, n: int) -> list[dict]:
    return rows.filter(pl.col("chr_name") != "X").head(n).to_dicts()


def _scoring(rows: list[dict], refs: list[str | None], freqs: list[float] | None = None) -> pl.LazyFrame:
    """Real rows plus the reference allele each test needs (None = not known)."""
    data = {
        "chr_name": [r["chr_name"] for r in rows],
        "chr_position": [r["chr_position"] for r in rows],
        "effect_allele": [r["effect_allele"] for r in rows],
        "other_allele": [r["other_allele"] for r in rows],
        "effect_weight": [r["effect_weight"] for r in rows],
        "reference_allele": refs,
    }
    schema = {
        "chr_name": pl.Utf8, "chr_position": pl.Int64, "effect_allele": pl.Utf8,
        "other_allele": pl.Utf8, "effect_weight": pl.Float64, "reference_allele": pl.Utf8,
    }
    if freqs is not None:
        data["allelefrequency_effect"] = freqs
        schema["allelefrequency_effect"] = pl.Float64
    return pl.DataFrame(data, schema=schema).lazy()


def _genotypes(records: list[tuple[str, int, str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        records,
        schema={"chrom": pl.Utf8, "pos": pl.Int64, "ref": pl.Utf8, "alt": pl.Utf8, "GT": pl.Utf8},
        orient="row",
    )


def _positions(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        {"chrom": [str(r["chr_name"]) for r in rows], "pos": [int(r["chr_position"]) for r in rows]},
        schema={"chrom": pl.Utf8, "pos": pl.Int64},
    )


def _score(engine: str, tmp_path: Path, genotypes: pl.DataFrame, scoring: pl.LazyFrame, **kwargs) -> PRSResult:
    kwargs.setdefault("genotype_input_mode", "variant_only")
    kwargs.setdefault("sample_karyotype", Karyotype.XX)
    if engine == "polars":
        return compute_prs(vcf_path="", scoring_file=scoring, genotypes_lf=genotypes.lazy(), **kwargs)
    parquet = tmp_path / f"g_{len(list(tmp_path.iterdir()))}.parquet"
    genotypes.write_parquet(parquet)
    return compute_prs_duckdb(vcf_path="", scoring_file=scoring, genotypes_parquet=parquet, **kwargs)


def _het(row: dict) -> tuple[str, int, str, str, str]:
    return (str(row["chr_name"]), int(row["chr_position"]), row["other_allele"], row["effect_allele"], "0/1")


@pytest.mark.parametrize("engine", ENGINES)
class TestCallableSet:
    """r0 is called het; r1 (effect = REF) and r2 (effect != REF) are absent with a known REF."""

    def _case(self, pgs30: pl.DataFrame) -> tuple[list[dict], pl.LazyFrame, pl.DataFrame]:
        rows = _autosomal(pgs30, 4)
        r1, r2 = rows[1], rows[2]
        scoring = _scoring(rows, [None, r1["effect_allele"], r2["other_allele"], None])
        return rows, scoring, _genotypes([_het(rows[0])])

    def test_outside_the_set_is_missing(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, geno = self._case(pgs30)
        w = [r["effect_weight"] for r in rows]
        outside = _positions([rows[0], rows[3]])  # neither absent row is callable
        strict = _score(engine, tmp_path, geno, scoring, reference_restoration=outside, scoring_contract=STRICT)
        default = _score(engine, tmp_path, geno, scoring, reference_restoration=outside)
        assert strict.score == pytest.approx(w[0])
        assert (strict.variants_matched, strict.variants_callable_reference, strict.variants_assumed_hom_ref) == (1, 0, 0)
        assert strict.variants_unscorable_absent == 3
        assert strict.scoring_contract == "strict"
        # The default still reads an absent row with its own REF as hom-ref.
        assert default.score == pytest.approx(w[0] + 2 * w[1])
        assert (default.variants_matched, default.variants_assumed_hom_ref, default.variants_callable_reference) == (3, 2, 0)
        assert default.scoring_contract == "default"

    def test_inside_the_set_is_callable_reference(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, geno = self._case(pgs30)
        w = [r["effect_weight"] for r in rows]
        inside = _positions(rows[:3])
        strict = _score(engine, tmp_path, geno, scoring, reference_restoration=inside, scoring_contract=STRICT)
        assert strict.score == pytest.approx(w[0] + 2 * w[1])
        assert strict.variants_callable_reference == 2
        assert strict.variants_assumed_hom_ref == 0
        assert strict.variants_matched == 3
        assert strict.variants_unscorable_absent == 1
        assert strict.weight_mass_matched == pytest.approx(sum(abs(x) for x in w[:3]))
        assert strict.weight_mass_coverage == pytest.approx(sum(abs(x) for x in w[:3]) / sum(abs(x) for x in w))

    def test_a_parquet_path_is_a_callable_set(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, geno = self._case(pgs30)
        path = tmp_path / "callable.parquet"
        _positions(rows[1:2]).write_parquet(path)
        strict = _score(engine, tmp_path, geno, scoring, reference_restoration=path, scoring_contract=STRICT)
        assert strict.variants_callable_reference == 1
        assert strict.score == pytest.approx(rows[0]["effect_weight"] + 2 * rows[1]["effect_weight"])

    def test_allele_mismatch_inside_the_set_stays_missing(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, _ = self._case(pgs30)
        r1 = rows[1]
        # An indel record at r1's position: not r1's SNV, so r1 reads as absent.
        geno = _genotypes([_het(rows[0]), (str(r1["chr_name"]), int(r1["chr_position"]), r1["effect_allele"] + "T", r1["effect_allele"], "0/1")])
        inside = _positions(rows[:3])
        strict = _score(engine, tmp_path, geno, scoring, reference_restoration=inside, scoring_contract=STRICT)
        default = _score(engine, tmp_path, geno, scoring, reference_restoration=inside)
        assert strict.variants_allele_mismatch == default.variants_allele_mismatch == 1
        assert strict.variants_callable_reference == 1  # r2 only
        assert strict.score == pytest.approx(rows[0]["effect_weight"])
        assert default.score == pytest.approx(rows[0]["effect_weight"] + 2 * r1["effect_weight"])

    def test_duckdb_chunks_carry_the_counter(
        self, engine: str, tmp_path: Path, pgs30: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows, scoring, geno = self._case(pgs30)
        inside = _positions(rows[:3])
        whole = _score(engine, tmp_path, geno, scoring, reference_restoration=inside, scoring_contract=STRICT)
        monkeypatch.setenv("PRS_SCORING_JOIN_CHUNK_SIZE", "1")  # one scoring row per DuckDB join
        chunked = _score("duckdb", tmp_path, geno, scoring, reference_restoration=inside, scoring_contract=STRICT)
        for field in ("score", "variants_matched", "variants_callable_reference", "variants_unscorable_absent",
                      "weight_mass_matched"):
            assert getattr(chunked, field) == pytest.approx(getattr(whole, field)), field

    def test_engines_agree(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, geno = self._case(pgs30)
        inside = _positions(rows[:3])
        other = "duckdb" if engine == "polars" else "polars"
        a = _score(engine, tmp_path, geno, scoring, reference_restoration=inside, scoring_contract=STRICT)
        b = _score(other, tmp_path, geno, scoring, reference_restoration=inside, scoring_contract=STRICT)
        for field in ("score", "variants_matched", "variants_callable_reference", "variants_unscorable_absent",
                      "variants_assumed_hom_ref", "weight_mass_matched", "weight_mass_coverage", "variants_hemizygous"):
            assert getattr(a, field) == pytest.approx(getattr(b, field)), field


@pytest.mark.parametrize("engine", ENGINES)
def test_male_non_par_x_callable_reference_is_one_copy(engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
    x_row = pgs30.filter(pl.col("chr_name") == "X").head(1).to_dicts()[0]
    rows = [*_autosomal(pgs30, 1), x_row]
    scoring = _scoring(rows, [None, x_row["effect_allele"]])
    geno = _genotypes([_het(rows[0])])
    kwargs = dict(reference_restoration=_positions([x_row]), sample_karyotype=Karyotype.XY)
    strict = _score(engine, tmp_path, geno, scoring, scoring_contract=STRICT, **kwargs)
    default = _score(engine, tmp_path, geno, scoring, **kwargs)
    assert strict.score == pytest.approx(rows[0]["effect_weight"] + x_row["effect_weight"])
    assert strict.score == pytest.approx(default.score)
    assert (strict.variants_callable_reference, strict.variants_assumed_hom_ref) == (1, 0)
    assert strict.variants_hemizygous == default.variants_hemizygous == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_strict_without_a_set_is_present_only(engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
    rows = _autosomal(pgs30, 5)
    scoring = _scoring(rows, [None, rows[1]["effect_allele"], rows[2]["effect_allele"], None, rows[4]["other_allele"]])
    r2, r3 = rows[2], rows[3]
    geno = _genotypes([
        _het(rows[0]),
        (str(r2["chr_name"]), int(r2["chr_position"]), r2["effect_allele"] + "A", r2["effect_allele"], "1/1"),  # mismatch
        (str(r3["chr_name"]), int(r3["chr_position"]), r3["other_allele"], r3["effect_allele"], "./."),  # no-call
    ])
    strict = _score(engine, tmp_path, geno, scoring, scoring_contract=STRICT)
    present = _score(engine, tmp_path, geno, scoring, genotype_input_mode="plink_present_only")
    assert strict.score == pytest.approx(present.score)
    assert strict.variants_matched == present.variants_matched == 1
    assert strict.variants_callable_reference == 0
    assert strict.genotype_input_mode == "variant_only"


@pytest.mark.parametrize("engine", ENGINES)
def test_all_sites_input_keeps_its_mode(engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
    rows = _autosomal(pgs30, 3)
    scoring = _scoring(rows, [None, rows[1]["effect_allele"], None])
    geno = _genotypes([_het(rows[0])])
    kwargs = dict(genotype_input_mode="all_sites", reference_restoration=_positions(rows))
    strict = _score(engine, tmp_path, geno, scoring, scoring_contract=STRICT, **kwargs)
    default = _score(engine, tmp_path, geno, scoring, **kwargs)
    assert strict.score == pytest.approx(default.score) == pytest.approx(rows[0]["effect_weight"])
    assert strict.variants_matched == default.variants_matched == 1
    assert strict.variants_callable_reference == 0


class TestRefusals:
    @pytest.mark.parametrize("engine", ENGINES)
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"maf_fill": True},
            {"reference_restoration": True},
            {"reference_restoration": Chip.GSA_V3},
        ],
        ids=["maf_fill", "whole_genome", "chip"],
    )
    def test_engines_refuse(self, engine: str, kwargs: dict, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows = _autosomal(pgs30, 2)
        scoring = _scoring(rows, [None, None], freqs=[0.3, 0.4])
        geno = _genotypes([_het(rows[0])])
        with pytest.raises(ValueError, match="strict"):
            _score(engine, tmp_path, geno, scoring, scoring_contract=STRICT, **kwargs)

    def test_batch_refuses_before_scoring(self, tmp_path: Path) -> None:
        # Raised up front, not recorded as a per-score failure.
        with pytest.raises(ValueError, match="strict"):
            compute_prs_batch(
                vcf_path=tmp_path / "none.parquet", pgs_ids=["PGS000030"],
                reference_restoration=True, scoring_contract=STRICT,
            )

    def test_catalog_batch_refuses_before_scoring(self, tmp_path: Path) -> None:
        catalog = PRSCatalog(cache_dir=resolve_cache_dir())
        with pytest.raises(ValueError, match="strict"):
            catalog.compute_prs_batch(
                vcf_path=tmp_path / "none.parquet", pgs_ids=["PGS000030"],
                reference_restoration=Chip.GSA_V3, scoring_contract=STRICT,
            )

    def test_catalog_refuses_a_required_precomputed_result(self, tmp_path: Path) -> None:
        catalog = PRSCatalog(cache_dir=resolve_cache_dir())
        with pytest.raises(ValueError, match="strict"):
            catalog.compute_prs(
                vcf_path=tmp_path / "none.parquet", pgs_id="PGS000030",
                precomputed_policy="require", scoring_contract=STRICT,
            )

    @pytest.mark.parametrize(
        ("flags", "message"),
        [(["--reference-restoration", "wgs"], "callability"), (["--precomputed", "require"], "precomputed")],
    )
    def test_cli_refuses(self, flags: list[str], message: str, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from just_prs.cli import app

        genotypes = tmp_path / "g.parquet"
        _genotypes([("1", 1, "A", "G", "0/1")]).write_parquet(genotypes)
        result = CliRunner().invoke(
            app, ["compute", "--vcf", str(genotypes), "--pgs-id", "PGS000030", "--strict", *flags]
        )
        assert result.exit_code == 1
        assert message in " ".join(result.output.split())

    @pytest.mark.parametrize("kwargs", [{"ld_proxy": True, "maf_fill": False}, {"ld_proxy": False, "maf_fill": True}, {}])
    def test_array_refuses_proxies_and_frequency_fill(self, kwargs: dict, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="strict"):
            compute_array_prs(
                array_path=tmp_path / "missing.txt", scoring_file="PGS000030",
                scoring_contract=STRICT, **kwargs,
            )


def _hwe(rows: list[dict], freqs: list[float], copies: list[int] | None = None) -> tuple[float, float]:
    """Hardy–Weinberg mean and SD of sum(w * dose) over ``rows`` (dose ~ Binomial(copies, f))."""
    copies = copies or [2] * len(rows)
    mean = sum(r["effect_weight"] * c * f for r, f, c in zip(rows, freqs, copies))
    var = sum(r["effect_weight"] ** 2 * c * f * (1 - f) for r, f, c in zip(rows, freqs, copies))
    return mean, var**0.5


@pytest.mark.parametrize("engine", ENGINES)
class TestMatchedTermStatistics:
    """A4: a strict score's theoretical mean/SD cover exactly the terms its sum covers."""

    FREQS = [0.3, 0.4, 0.2, 0.15]

    def _case(self, pgs30: pl.DataFrame) -> tuple[list[dict], pl.LazyFrame]:
        rows = _autosomal(pgs30, 4)
        return rows, _scoring(rows, [None, rows[1]["effect_allele"], None, None], freqs=self.FREQS)

    def test_partial_score_is_placed_on_its_matched_terms(
        self, engine: str, tmp_path: Path, pgs30: pl.DataFrame
    ) -> None:
        rows, scoring = self._case(pgs30)
        geno = _genotypes([_het(rows[0])])
        callable_set = _positions(rows[1:2])  # r1 callable reference; r2, r3 missing
        strict = _score(engine, tmp_path, geno, scoring, reference_restoration=callable_set, scoring_contract=STRICT)
        default = _score(engine, tmp_path, geno, scoring)
        assert strict.weight_mass_coverage is not None and strict.weight_mass_coverage < 1
        mean, sd = _hwe(rows[:2], self.FREQS[:2])
        assert strict.theoretical_mean == pytest.approx(mean)
        assert strict.theoretical_std == pytest.approx(sd)
        assert strict.z_score == pytest.approx((strict.score - mean) / sd)
        assert strict.percentile is not None
        assert strict.percentile_method == "theoretical_matched_terms"
        assert strict.theoretical_basis == "matched_terms"
        assert (strict.reference_mean, strict.reference_std) == (strict.theoretical_mean, strict.theoretical_std)
        # The default sums its own matched terms (B4): r0 observed and r1 assumed
        # hom-ref; the unscorable r2 and r3 move neither the sum nor the mean.
        assert default.theoretical_mean == pytest.approx(mean)
        assert default.theoretical_std == pytest.approx(sd)
        assert default.percentile_method == "theoretical"
        assert default.theoretical_basis == "matched_terms"

    def test_equals_a_full_score_of_just_the_matched_rows(
        self, engine: str, tmp_path: Path, pgs30: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ground truth: the partial statistics are the full statistics of a file holding only the matched rows."""
        rows, scoring = self._case(pgs30)
        geno = _genotypes([_het(rows[0])])
        callable_set = _positions(rows[1:2])
        partial = _score(engine, tmp_path, geno, scoring, reference_restoration=callable_set, scoring_contract=STRICT)
        only_matched = _scoring(rows[:2], [None, rows[1]["effect_allele"]], freqs=self.FREQS[:2])
        full = _score(engine, tmp_path, geno, only_matched, reference_restoration=callable_set, scoring_contract=STRICT)
        assert full.weight_mass_coverage == pytest.approx(1.0)
        monkeypatch.setenv("PRS_SCORING_JOIN_CHUNK_SIZE", "1")  # one scoring row per DuckDB join
        chunked = _score("duckdb", tmp_path, geno, scoring, reference_restoration=callable_set, scoring_contract=STRICT)
        for field in ("score", "theoretical_mean", "theoretical_std", "z_score", "percentile"):
            assert getattr(partial, field) == pytest.approx(getattr(full, field)), field
            assert getattr(chunked, field) == pytest.approx(getattr(full, field)), field

    def test_full_score_matches_the_default_statistics(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring = self._case(pgs30)
        geno = _genotypes([_het(r) for r in rows])
        strict = _score(engine, tmp_path, geno, scoring, scoring_contract=STRICT)
        default = _score(engine, tmp_path, geno, scoring)
        assert strict.weight_mass_coverage == pytest.approx(1.0)
        assert strict.theoretical_mean == pytest.approx(default.theoretical_mean)
        assert strict.theoretical_std == pytest.approx(default.theoretical_std)
        assert strict.percentile == pytest.approx(default.percentile)
        assert strict.percentile_method == "theoretical_matched_terms"

    def test_a_matched_term_without_a_frequency_withholds_them(
        self, engine: str, tmp_path: Path, pgs30: pl.DataFrame
    ) -> None:
        rows = _autosomal(pgs30, 3)
        scoring = _scoring(rows, [None, None, None], freqs=[0.3, None, 0.2])
        geno = _genotypes([_het(rows[0]), _het(rows[1])])
        strict = _score(engine, tmp_path, geno, scoring, scoring_contract=STRICT)
        for field in ("theoretical_mean", "theoretical_std", "percentile", "percentile_method",
                      "z_score", "reference_mean", "reference_std", "theoretical_basis"):
            assert getattr(strict, field) is None, field
        assert strict.has_allele_frequencies is True
        # The same gap on an unmatched row does not matter: it is not in the sum.
        unmatched_gap = _score(engine, tmp_path, _genotypes([_het(rows[0]), _het(rows[2])]), scoring, scoring_contract=STRICT)
        assert unmatched_gap.theoretical_mean == pytest.approx(_hwe([rows[0], rows[2]], [0.3, 0.2])[0])

    def test_a_fixed_allele_adds_its_dose_to_the_mean(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows = _autosomal(pgs30, 2)
        scoring = _scoring(rows, [None, None], freqs=[0.3, 1.0])
        geno = _genotypes([_het(rows[0]), _het(rows[1])])
        strict = _score(engine, tmp_path, geno, scoring, scoring_contract=STRICT)
        assert strict.theoretical_mean == pytest.approx(2 * 0.3 * rows[0]["effect_weight"] + 2 * rows[1]["effect_weight"])
        assert strict.theoretical_std == pytest.approx(_hwe(rows[:1], [0.3])[1])

    def test_two_matched_terms_at_one_site_withhold_them(
        self, engine: str, tmp_path: Path, pgs30: pl.DataFrame
    ) -> None:
        row = _autosomal(pgs30, 1)[0]
        third = next(b for b in "ACGT" if b not in (row["effect_allele"], row["other_allele"]))
        second = {**row, "effect_allele": third, "effect_weight": 0.5}
        scoring = _scoring([row, second], [row["other_allele"]] * 2, freqs=[0.3, 0.1])
        # A multi-allelic record carrying both effect alleles: both rows are matched.
        site = (str(row["chr_name"]), int(row["chr_position"]))
        both = _genotypes([(*site, row["other_allele"], f"{row['effect_allele']},{third}", "1/2")])
        strict = _score(engine, tmp_path, both, scoring, scoring_contract=STRICT)
        assert strict.variants_matched == 2
        assert strict.theoretical_mean is None and strict.percentile is None
        # A biallelic record matches both rows too (the second with dose 0): still two
        # dependent terms at one site.
        one = _genotypes([(*site, row["other_allele"], row["effect_allele"], "0/1")])
        biallelic = _score(engine, tmp_path, one, scoring, scoring_contract=STRICT)
        assert biallelic.variants_matched == 2
        assert biallelic.theoretical_mean is None
        # The file's first row alone at that site gets its statistics.
        alone = _score(engine, tmp_path, one, _scoring([row], [row["other_allele"]], freqs=[0.3]),
                       scoring_contract=STRICT)
        assert alone.theoretical_mean == pytest.approx(_hwe([row], [0.3])[0])

    def test_a_mans_x_term_counts_one_copy(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        x_row = pgs30.filter(pl.col("chr_name") == "X").head(1).to_dicts()[0]
        rows = [*_autosomal(pgs30, 1), x_row]
        scoring = _scoring(rows, [None, x_row["effect_allele"]], freqs=[0.3, 0.4])
        geno = _genotypes([_het(rows[0])])
        strict = _score(
            engine, tmp_path, geno, scoring, scoring_contract=STRICT,
            reference_restoration=_positions([x_row]), sample_karyotype=Karyotype.XY,
        )
        mean, sd = _hwe(rows, [0.3, 0.4], copies=[2, 1])
        assert strict.theoretical_mean == pytest.approx(mean)
        assert strict.theoretical_std == pytest.approx(sd)

    def test_per_dosage_weights_get_none(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows = _autosomal(pgs30, 2)
        scoring = (
            _scoring(rows, [None, None], freqs=[0.3, 0.4])
            .drop("effect_weight")
            .with_columns(
                pl.lit(0.0).alias("dosage_0_weight"), pl.lit(0.1).alias("dosage_1_weight"),
                pl.lit(0.3).alias("dosage_2_weight"),
            )
        )
        strict = _score(engine, tmp_path, _genotypes([_het(rows[0])]), scoring, scoring_contract=STRICT)
        assert strict.theoretical_mean is None and strict.percentile is None


@pytest.mark.parametrize("engine", ENGINES)
class TestDefaultMatchedTermStatistics:
    """B4: the default's theoretical mean/SD cover exactly the terms its sum covers too."""

    FREQS = [0.3, 0.4, 0.2, 0.15]

    def _case(self, pgs30: pl.DataFrame) -> tuple[list[dict], pl.LazyFrame, pl.DataFrame]:
        rows = _autosomal(pgs30, 4)
        # r0 observed, r1 absent with a known reference (assumed hom-ref), r2 and r3
        # absent with no reference (unscorable unless frequency-filled).
        scoring = _scoring(rows, [None, rows[1]["effect_allele"], None, None], freqs=self.FREQS)
        return rows, scoring, _genotypes([_het(rows[0])])

    def test_unscorable_rows_move_neither_sum_nor_mean(
        self, engine: str, tmp_path: Path, pgs30: pl.DataFrame
    ) -> None:
        rows, scoring, geno = self._case(pgs30)
        default = _score(engine, tmp_path, geno, scoring)
        assert default.variants_unscorable_absent == 2
        mean, sd = _hwe(rows[:2], self.FREQS[:2])
        assert default.theoretical_mean == pytest.approx(mean)
        assert default.theoretical_std == pytest.approx(sd)
        assert default.z_score == pytest.approx((default.score - mean) / sd)
        assert default.percentile_method == "theoretical"
        assert default.theoretical_basis == "matched_terms"
        # Ground truth: the full statistics of a file holding only the matched rows.
        only_matched = _scoring(rows[:2], [None, rows[1]["effect_allele"]], freqs=self.FREQS[:2])
        full = _score(engine, tmp_path, geno, only_matched)
        for field in ("score", "theoretical_mean", "theoretical_std", "z_score", "percentile"):
            assert getattr(default, field) == pytest.approx(getattr(full, field)), field

    def test_a_frequency_filled_row_adds_its_mean_and_no_variance(
        self, engine: str, tmp_path: Path, pgs30: pl.DataFrame
    ) -> None:
        rows, scoring, geno = self._case(pgs30)
        unfilled = _score(engine, tmp_path, geno, scoring)
        filled = _score(engine, tmp_path, geno, scoring, maf_fill=True)
        assert filled.variants_maf_filled == 2
        assert filled.theoretical_mean == pytest.approx(_hwe(rows, self.FREQS)[0])
        assert filled.theoretical_std == pytest.approx(_hwe(rows[:2], self.FREQS[:2])[1])
        # A filled row adds the same constant to the score and the mean: z stays put.
        assert filled.score - unfilled.score == pytest.approx(filled.theoretical_mean - unfilled.theoretical_mean)
        assert filled.z_score == pytest.approx(unfilled.z_score)

    def test_a_matched_row_without_a_frequency_withholds_them(
        self, engine: str, tmp_path: Path, pgs30: pl.DataFrame
    ) -> None:
        rows = _autosomal(pgs30, 3)
        scoring = _scoring(rows, [None, None, None], freqs=[0.3, None, 0.2])
        default = _score(engine, tmp_path, _genotypes([_het(rows[0]), _het(rows[1])]), scoring)
        for field in ("theoretical_mean", "theoretical_std", "percentile", "percentile_method",
                      "z_score", "theoretical_basis"):
            assert getattr(default, field) is None, field
        assert default.has_allele_frequencies is True

    def test_a_mans_x_term_counts_one_copy(self, engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        x_row = pgs30.filter(pl.col("chr_name") == "X").head(1).to_dicts()[0]
        rows = [*_autosomal(pgs30, 1), x_row]
        scoring = _scoring(rows, [None, None], freqs=[0.3, 0.4])
        geno = _genotypes([_het(rows[0]), (str(x_row["chr_name"]), int(x_row["chr_position"]),
                                           x_row["other_allele"], x_row["effect_allele"], "1")])
        default = _score(engine, tmp_path, geno, scoring, sample_karyotype=Karyotype.XY)
        mean, sd = _hwe(rows, [0.3, 0.4], copies=[2, 1])
        assert default.theoretical_mean == pytest.approx(mean)
        assert default.theoretical_std == pytest.approx(sd)


class TestCatalog:
    def _genotypes(self) -> pl.DataFrame:
        rows = _real_rows("PGS001108").head(40).to_dicts()
        assert len(rows) == 40
        return _genotypes([_het(r) for r in rows])

    def test_strict_never_asks_for_a_precomputed_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import just_prs.prs_catalog as prs_catalog

        def refuse(**_: object) -> None:
            raise AssertionError("strict must not consult a precomputed public result")

        monkeypatch.setattr(prs_catalog, "resolve_official_prs", refuse)
        monkeypatch.setattr(prs_catalog, "lookup_precomputed_prs", refuse)
        catalog = PRSCatalog(cache_dir=resolve_cache_dir())
        geno = self._genotypes().lazy()
        single = catalog.compute_prs(
            vcf_path="", pgs_id="PGS001108", genotypes_lf=geno, genotype_input_mode="variant_only",
            scoring_contract=STRICT,
        )
        batch = catalog.compute_prs_batch(
            vcf_path="", pgs_ids=["PGS001108"], genotypes_lf=geno, genotype_input_mode="variant_only",
            scoring_contract=STRICT,
        )
        assert batch.n_failed == 0
        assert single.computation_source == "computed"
        for result in (single, batch.results[0]):
            assert result.scoring_contract == "strict"
            assert result.variants_matched == result.variants_observed == 40

    def test_partial_strict_score_gets_no_reference_percentile(self) -> None:
        catalog = PRSCatalog(cache_dir=resolve_cache_dir())
        geno = self._genotypes().lazy()
        kwargs = dict(vcf_path="", pgs_id="PGS001108", genotypes_lf=geno,
                      genotype_input_mode="variant_only", precomputed_policy="off")
        strict = catalog.compute_prs(scoring_contract=STRICT, **kwargs)
        default = catalog.compute_prs(**kwargs)
        best = catalog.best_performance().collect()
        enriched_default = enrich_prs_result(default, catalog, best)
        enriched_strict = enrich_prs_result(strict, catalog, best)
        assert strict.weight_mass_coverage is not None and strict.weight_mass_coverage < 1
        # The same partial sum gets a reference-panel percentile under the default...
        assert enriched_default.percentile is not None
        # ...and none under strict, nor any per-population one.
        assert enriched_strict.percentile is None
        assert enriched_strict.z_score is None
        assert enriched_strict.all_population_percentiles == ""


    def test_partial_strict_score_keeps_its_matched_terms_percentile(self, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        """Enrichment keeps the A4 percentile, labelled, and adds no reference-panel one."""
        catalog = PRSCatalog(cache_dir=resolve_cache_dir())
        rows = _autosomal(pgs30, 3)
        scoring = _scoring(rows, [None, None, None], freqs=[0.3, 0.4, 0.2])
        strict = compute_prs(
            vcf_path="", scoring_file=scoring, genotypes_lf=_genotypes([_het(rows[0])]).lazy(),
            genotype_input_mode="variant_only", sample_karyotype=Karyotype.XX,
            pgs_id="PGS000030", scoring_contract=STRICT,
        )
        assert strict.percentile_method == "theoretical_matched_terms"
        enriched = enrich_prs_result(strict, catalog, catalog.best_performance().collect())
        assert enriched.percentile == strict.percentile
        assert enriched.percentile_method == "theoretical_matched_terms"
        assert enriched.z_score == pytest.approx(strict.z_score)
        assert enriched.all_population_percentiles == ""
        assert enriched.percentile_reliable is False
        assert "scored variants" in enriched.percentile_caveat


def _anton_parquet() -> Path:
    from just_prs.normalize import VcfFilterConfig, normalize_vcf

    test_dir = resolve_cache_dir() / "test-data"
    vcf = test_dir / "antonkulaga.vcf"
    if not vcf.exists():
        pytest.skip(f"anton VCF not cached at {vcf}")
    out = test_dir / "antonkulaga_pass_normalized.parquet"
    if not out.exists() or out.stat().st_mtime < vcf.stat().st_mtime:
        normalize_vcf(vcf, out, config=VcfFilterConfig(pass_filters=["PASS", "."]))
    return out


@pytest.mark.parametrize("pgs_id", ["PGS000030", "PGS001108"])
def test_default_contract_is_unchanged_on_a_real_genome(pgs_id: str) -> None:
    """Every PRSResult field but the two new ones: omitted == explicit DEFAULT, both engines."""
    parquet = _anton_parquet()
    new_fields = {"scoring_contract", "variants_callable_reference"}
    common = dict(vcf_path="", scoring_file=pgs_id, pgs_id=pgs_id)
    pairs = [
        (compute_prs(genotypes_lf=pl.scan_parquet(parquet), **common),
         compute_prs(genotypes_lf=pl.scan_parquet(parquet), scoring_contract=ScoringContract.DEFAULT, **common)),
        (compute_prs_duckdb(genotypes_parquet=parquet, **common),
         compute_prs_duckdb(genotypes_parquet=parquet, scoring_contract=ScoringContract.DEFAULT, **common)),
    ]
    for omitted, explicit in pairs:
        a, b = omitted.model_dump(exclude=new_fields), explicit.model_dump(exclude=new_fields)
        assert a.keys() == b.keys()
        for key, value in a.items():
            if isinstance(value, float):
                # DuckDB's parallel SUM can differ in the last digit between two runs.
                assert b[key] == pytest.approx(value, rel=1e-12, abs=0.0), key
            else:
                assert b[key] == value, key
        assert (omitted.scoring_contract, omitted.variants_callable_reference) == ("default", 0)
        assert explicit.variants_assumed_hom_ref == omitted.variants_assumed_hom_ref


@pytest.mark.parametrize("engine", ENGINES)
def test_universe_reference_counts_only_inside_the_set(engine: str, tmp_path: Path, pgs30: pl.DataFrame) -> None:
    """A REF from the universe makes a callable reference only where the set says callable."""
    from just_prs.prs import prepare_reference_universe

    rows = _autosomal(pgs30, 3)
    scoring = _scoring(rows, [None, None, None])
    universe_path = tmp_path / "universe.parquet"
    pl.DataFrame(
        {
            "chrom": [str(r["chr_name"]) for r in rows[1:]],
            "pos": [int(r["chr_position"]) for r in rows[1:]],
            "ref": [rows[1]["effect_allele"], rows[2]["other_allele"]],
            "ref_source": ["panel", "panel"],
        },
        schema={"chrom": pl.Utf8, "pos": pl.Int64, "ref": pl.Utf8, "ref_source": pl.Utf8},
    ).write_parquet(universe_path)
    universe = prepare_reference_universe(universe_path, genome_build="GRCh38")
    geno = _genotypes([_het(rows[0])])
    kwargs = dict(reference_restoration=_positions(rows[1:2]), reference_universe=universe)
    strict = _score(engine, tmp_path, geno, scoring, scoring_contract=STRICT, **kwargs)
    default = _score(engine, tmp_path, geno, scoring, **kwargs)
    assert (strict.variants_callable_reference, strict.variants_ref_resolved_panel) == (1, 1)
    assert strict.score == pytest.approx(rows[0]["effect_weight"] + 2 * rows[1]["effect_weight"])
    assert strict.variants_unscorable_absent == 1
    # The default fills both universe REFs and reads both rows as hom-ref.
    assert (default.variants_assumed_hom_ref, default.variants_ref_resolved_panel) == (2, 2)


def test_shared_duckdb_connection_is_left_clean(tmp_path: Path, pgs30: pl.DataFrame) -> None:
    """A prepared genotype connection outlives a strict call: its callable set is unregistered."""
    from just_prs.prs import prepare_genotype_tables

    rows = _autosomal(pgs30, 3)
    scoring = _scoring(rows, [None, rows[1]["effect_allele"], None])
    parquet = tmp_path / "g.parquet"
    _genotypes([_het(rows[0])]).write_parquet(parquet)
    common = dict(vcf_path="", scoring_file=scoring, genotype_input_mode="variant_only",
                  sample_karyotype=Karyotype.XX)
    fresh_default = compute_prs_duckdb(genotypes_parquet=parquet, **common)
    tables = prepare_genotype_tables({"s": parquet})
    try:
        shared = dict(genotype_tables=tables, genotype_table_key="s", **common)
        strict = compute_prs_duckdb(reference_restoration=_positions(rows[1:2]), scoring_contract=STRICT, **shared)
        default = compute_prs_duckdb(**shared)
        again = compute_prs_duckdb(reference_restoration=_positions(rows[1:2]), scoring_contract=STRICT, **shared)
        registered = {r[0] for r in tables.conn.execute("SELECT view_name FROM duckdb_views()").fetchall()}
    finally:
        tables.close()
    assert strict.variants_callable_reference == again.variants_callable_reference == 1
    assert default.score == pytest.approx(fresh_default.score)
    assert default.variants_assumed_hom_ref == fresh_default.variants_assumed_hom_ref == 1
    assert "callable_scope" not in registered


def test_strict_array_scores_its_own_calls_only(tmp_path: Path, pgs30: pl.DataFrame) -> None:
    rows = _autosomal(pgs30, 2)
    r0, r1 = rows
    array = tmp_path / "genome.txt"
    array.write_text(
        "# rsid\tchromosome\tposition\tgenotype\n"
        f"rs1\t{r0['chr_name']}\t{r0['chr_position']}\t{r0['other_allele']}{r0['effect_allele']}\n"
    )
    scoring = _scoring(rows, [None, r1["effect_allele"]])
    common = dict(array_path=array, scoring_file=scoring, genome_build="GRCh38", cache_dir=tmp_path,
                  pgs_id="PGS000030", ld_proxy=False, maf_fill=False, chip="unknown",
                  strand_flips=empty_strand_flips())
    strict = compute_array_prs(scoring_contract=STRICT, **common)
    default = compute_array_prs(**common)
    assert strict.score == pytest.approx(r0["effect_weight"])
    assert (strict.variants_matched, strict.variants_assumed_hom_ref, strict.variants_callable_reference) == (1, 0, 0)
    assert strict.scoring_contract == "strict"
    assert default.variants_assumed_hom_ref == 1


def test_cli_strict_partial_custom_score_gets_no_percentile(
    tmp_path: Path, pgs30: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`prs compute --strict --scoring-file` withholds the custom-file percentiles of a partial score."""
    from typer.testing import CliRunner

    import just_prs.custom_scores as custom_scores
    from just_prs.cli import app

    asked: list[float] = []
    monkeypatch.setattr(custom_scores, "custom_percentiles", lambda _file, score: asked.append(score) or {})
    scoring_file = ensure_scoring_file("PGS000030", resolve_cache_dir() / "scores", "GRCh38")
    genotypes = tmp_path / "g.parquet"
    _genotypes([_het(_autosomal(pgs30, 1)[0])]).write_parquet(genotypes)
    base = ["compute", "--vcf", str(genotypes), "--scoring-file", str(scoring_file), "--precomputed", "off"]

    strict = CliRunner().invoke(app, [*base, "--strict"])
    assert strict.exit_code == 0, strict.output
    assert "no 1000G percentile" in " ".join(strict.output.split())
    assert asked == []

    default = CliRunner().invoke(app, base)
    assert default.exit_code == 0, default.output
    assert "no 1000G percentile" not in " ".join(default.output.split())
    assert len(asked) == 1


def _extract(tmp_path: Path, genotypes: pl.DataFrame, scoring: pl.LazyFrame, **kwargs):
    from just_prs.contributions import extract_prs_contributions

    kwargs.setdefault("genotype_input_mode", "variant_only")
    kwargs.setdefault("sample_karyotype", Karyotype.XX)
    n = len(list(tmp_path.iterdir()))
    parquet = tmp_path / f"g_{n}.parquet"
    genotypes.write_parquet(parquet)
    return extract_prs_contributions(
        vcf_path="", scoring_file=scoring, genotypes_parquet=parquet, output=tmp_path / f"c_{n}.parquet", **kwargs
    )


def _by_pos(result) -> dict[int, dict]:
    return {int(r["pos"]): r for r in result.contributions.collect().to_dicts()}


class TestStrictContributions:
    """The per-term extractor under STRICT (A5: the multinomial reader needs one dose per term, missing kept apart).

    r0 is called het; r1 (effect = REF) and r2 (effect != REF) are absent with a known REF;
    r3 is absent with no known REF. Only r1 is in the callable set.
    """

    def _case(self, pgs30: pl.DataFrame) -> tuple[list[dict], pl.LazyFrame, pl.DataFrame]:
        rows = _autosomal(pgs30, 4)
        scoring = _scoring(rows, [None, rows[1]["effect_allele"], rows[2]["other_allele"], None])
        return rows, scoring, _genotypes([_het(rows[0])])

    def test_each_term_is_observed_callable_or_missing(self, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, geno = self._case(pgs30)
        callable_set = _positions(rows[1:2])
        extracted = _extract(tmp_path, geno, scoring, reference_restoration=callable_set, scoring_contract=STRICT)
        computed = _score("duckdb", tmp_path, geno, scoring, reference_restoration=callable_set, scoring_contract=STRICT)
        got = _by_pos(extracted)
        pos = [int(r["chr_position"]) for r in rows]
        assert [got[p]["status"] for p in pos] == ["observed", "callable_reference", "unscorable", "unscorable"]
        assert [got[p]["dosage"] for p in pos] == [1.0, 2.0, None, None]
        assert extracted.scoring_contract == "strict"
        assert extracted.score == pytest.approx(computed.score)
        assert computed.variants_matched == sum(got[p]["status"] in ("observed", "callable_reference") for p in pos)

    def test_default_reads_the_same_absent_rows_as_hom_ref(self, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, geno = self._case(pgs30)
        callable_set = _positions(rows[1:2])
        got = _by_pos(_extract(tmp_path, geno, scoring, reference_restoration=callable_set))
        r2 = got[int(rows[2]["chr_position"])]
        assert (r2["status"], r2["dosage"]) == ("restored_hom_ref", 0.0)  # strict: missing, not a zero dose

    def test_allele_mismatch_inside_the_set_stays_missing(self, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, _ = self._case(pgs30)
        r1 = rows[1]
        geno = _genotypes([_het(rows[0]), (str(r1["chr_name"]), int(r1["chr_position"]), r1["effect_allele"] + "T", r1["effect_allele"], "0/1")])
        got = _by_pos(_extract(tmp_path, geno, scoring, reference_restoration=_positions(rows[:3]), scoring_contract=STRICT))
        row = got[int(r1["chr_position"])]
        assert (row["status"], row["dosage"]) == ("allele_mismatch", None)
        assert got[int(rows[2]["chr_position"])]["status"] == "callable_reference"

    def test_all_sites_input_has_no_callable_reference(self, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        rows, scoring, geno = self._case(pgs30)
        got = _by_pos(_extract(
            tmp_path, geno, scoring, genotype_input_mode="all_sites",
            reference_restoration=_positions(rows), scoring_contract=STRICT,
        ))
        # All-sites joins present records only: an absent term has no row at all, and
        # a reader takes a term with no row as missing.
        assert set(got) == {int(rows[0]["chr_position"])}
        assert got[int(rows[0]["chr_position"])]["status"] == "observed"

    def test_chunked_matches_whole(self, tmp_path: Path, pgs30: pl.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
        rows, scoring, geno = self._case(pgs30)
        callable_set = _positions(rows[1:3])
        whole = _by_pos(_extract(tmp_path, geno, scoring, reference_restoration=callable_set, scoring_contract=STRICT))
        monkeypatch.setenv("PRS_SCORING_JOIN_CHUNK_SIZE", "1")
        chunked = _by_pos(_extract(tmp_path, geno, scoring, reference_restoration=callable_set, scoring_contract=STRICT))
        assert {p: (r["status"], r["dosage"]) for p, r in chunked.items()} == {
            p: (r["status"], r["dosage"]) for p, r in whole.items()
        }

    @pytest.mark.parametrize(
        "kwargs",
        [{"maf_fill": True}, {"reference_restoration": True}, {"reference_restoration": Chip.GSA_V3}],
    )
    def test_refuses_what_stands_in_for_a_genotype(self, kwargs: dict, tmp_path: Path, pgs30: pl.DataFrame) -> None:
        _, scoring, geno = self._case(pgs30)
        with pytest.raises(ValueError, match="strict scoring contract"):
            _extract(tmp_path, geno, scoring, scoring_contract=STRICT, **kwargs)
