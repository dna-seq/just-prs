"""A5: the module reader (docs/module-consumer-plan.md, "A5 design: the module reader").

Fixtures are real compiled modules. ``fixtures/modules/`` holds just-dna-compiler
tag v0.14.2's (unchanged at v0.15.0) ``reference_examples/hirisplex``, ``metaprs_cad``, ``metaprs_cad_override``
and ``rs334_dosage`` as authored
(YAML and CSV, MIT; their licensing.csv and README say where the numbers come
from), compiled here by the compiler itself (a dev dependency), offline from the
shipped ``resolution.csv``. A third module, ``metaprs_cad`` edited the way an
author would (overrides of the bound score, frequencies, an ancestry, a floor and
published references), is compiled the same way, so the override replay is checked
against the compiler's own ``effective_signature`` for a score whose terms differ
from the Catalog's.

Ground truths: the manifest's hashes (the replay), HIrisPlex's printed probabilities
(A6's test), the strict engine on the vendored Catalog CSV (the bound score), and an
independent read of anton's genotypes (the multinomial doses).
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("just_dna_compiler")

from just_prs.module_reader import (  # noqa: E402
    ModelLink,
    ModuleError,
    ModuleScoreStatus,
    read_module,
    score_module,
)
from just_prs.multinomial import evaluate_multinomial  # noqa: E402
from just_prs.prs import ScoringContract, compute_prs_duckdb, prepare_reference_universe  # noqa: E402
from just_prs.scoring import resolve_cache_dir  # noqa: E402

MODULES = Path(__file__).parent / "fixtures" / "modules"
CATALOG_CSV = MODULES / "metaprs_cad" / "catalog_score_terms.csv"

OVERRIDES = [
    # (rsid, chrom, start, ref, alts, effect_allele, coefficient)
    ("rs17035646", "1", "10736490", "", "", "A", "-0.05"),   # changed coefficient, placed
    ("rs880315", "1", "10736809", "", "", "T", "0"),         # a zero deletes
    ("rs12740374", "", "", "", "", "T", "-0.2"),             # rsID only, matched by rsID
    ("rs7528419", "1", "109274570", "", "", "G", "0.0026"),  # restates the Catalog: redundant
    ("", "22", "30000000", "A", "G", "G", "0.1"),            # a new key adds
]
EAS_QUANTILES = [(0.1, -0.3), (0.5, 0.1), (0.9, 0.5)]
FLOOR = 0.3
"""The edited local model's floor: below anton's present-call coverage of it (43.5%)."""


def _edited_metaprs(dst: Path) -> Path:
    """metaprs_cad with overrides, frequencies, an ancestry, a floor and score references."""
    shutil.copytree(MODULES / "metaprs_cad", dst)
    with (dst / "model_terms.csv").open() as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0])
    for row in rows:
        if row["model"] == "metaprs_cad_supplement":
            row["effect_allele_frequency"] = "0.3"
    for rsid, chrom, start, ref, alts, effect, coefficient in OVERRIDES:
        rows.append(dict(zip(fields, ["metaprs_cad_catalog", "", rsid, chrom, start, ref, alts, "", effect, "", coefficient, ""])))
    with (dst / "model_terms.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    with (dst / "meta.csv").open() as f:
        meta = list(csv.DictReader(f))
    meta[0]["training_ancestry"] = "EAS"
    meta[0]["weight_coverage_floor"] = str(FLOOR)
    with (dst / "meta.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(meta[0]))
        writer.writeheader()
        writer.writerows(meta)
    with (dst / "score_references.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "ancestry", "cohort", "statistic", "level", "value", "pmid", "doi"])
        for model in ("metaprs_cad_supplement", "metaprs_cad_catalog"):
            writer.writerow([model, "EAS", "CKB", "mean", "", "0.1", "35195259", ""])
            writer.writerow([model, "EAS", "CKB", "sd", "", "0.3", "35195259", ""])
            for level, value in EAS_QUANTILES:
                writer.writerow([model, "EAS", "CKB", "quantile", level, value, "35195259", ""])
    return dst


UNPLACED = ("rs999999999", "T", 0.05)
"""An rsID ``resolution.csv`` does not hold: the compiler keeps it, offline, with no placement."""


def _unplaced_metaprs(dst: Path) -> Path:
    """metaprs_cad with one supplement term the compile cannot place (its own module: an
    always-missing term would turn the edited module's scored supplement into a partial one)."""
    shutil.copytree(MODULES / "metaprs_cad", dst)
    rsid, effect, coefficient = UNPLACED
    with (dst / "model_terms.csv").open("a", newline="") as f:
        csv.writer(f).writerow(["metaprs_cad_supplement", "", rsid, "", "", "", "", "", effect, "", coefficient, ""])
    return dst


MIXED_CASE_HANDLE = "METAPRS_CAD_Catalog"


def _mixed_case_metaprs(dst: Path) -> Path:
    """metaprs_cad with one override whose model handle is spelled in another case than pgs.csv's:
    the format compares handles by ``key_text`` (case folded), and so does the compiler."""
    shutil.copytree(MODULES / "metaprs_cad", dst)
    with (dst / "model_terms.csv").open("a", newline="") as f:
        csv.writer(f).writerow([MIXED_CASE_HANDLE, "", "rs17035646", "1", "10736490", "", "", "", "A", "", "-0.05", ""])
    return dst


@pytest.fixture(scope="session")
def compiled(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    from just_dna_compiler.compiler.pipeline import compile_module

    root = tmp_path_factory.mktemp("modules")
    sources = {
        "hirisplex": MODULES / "hirisplex",
        "metaprs_cad": MODULES / "metaprs_cad",
        "metaprs_cad_override": MODULES / "metaprs_cad_override",
        "rs334_dosage": MODULES / "rs334_dosage",
        "metaprs_edited": _edited_metaprs(root / "src" / "metaprs_edited"),
        "metaprs_unplaced": _unplaced_metaprs(root / "src" / "metaprs_unplaced"),
        "metaprs_mixed_case": _mixed_case_metaprs(root / "src" / "metaprs_mixed_case"),
    }
    out: dict[str, Path] = {}
    for name, spec in sources.items():
        result = compile_module(spec, root / "out" / name)
        assert result.success, result.errors
        out[name] = result.output_dir
    return out


def _catalog_rows() -> pl.DataFrame:
    return pl.read_csv(CATALOG_CSV, schema_overrides={"chrom": pl.Utf8})


def _terms(model) -> set[tuple[str, int, str, float]]:
    return {(t.chrom, t.pos, t.effect_allele, t.coefficient) for t in model.terms}


# --- reading -------------------------------------------------------------------------------


class TestReading:
    def test_a_bound_model_with_no_overrides_is_the_catalog_score(self, compiled: dict[str, Path]) -> None:
        model = read_module(compiled["metaprs_cad"]).models["metaprs_cad_catalog"]
        base = _catalog_rows()
        assert model.bound is not None and model.bound.catalog_identical
        assert model.bound.pgs_id == "PGS002262"
        assert _terms(model) == set(zip(base["chrom"], base["start"], base["effect_allele"], base["coefficient"]))
        assert all(t.from_catalog for t in model.terms)
        assert model.result_id == "module:metaprs_cad/metaprs_cad_catalog"

    def test_overrides_replay_to_the_compilers_effective_terms(self, compiled: dict[str, Path]) -> None:
        """The read succeeds only if the replay hashes to the manifest; the terms are checked by hand too."""
        model = read_module(compiled["metaprs_edited"]).models["metaprs_cad_catalog"]
        assert model.bound is not None
        assert (model.bound.catalog_identical, model.bound.alteration) == (False, 4)
        base = {(c, s, e): w for c, s, e, w in _catalog_rows().select("chrom", "start", "effect_allele", "coefficient").iter_rows()}
        expected = dict(base)
        del expected[("1", 10736809, "T")]
        expected[("1", 10736490, "A")] = -0.05
        expected[("1", 109274968, "T")] = -0.2
        expected[("22", 30000000, "G")] = 0.1
        assert {(t.chrom, t.pos, t.effect_allele): t.coefficient for t in model.terms} == expected
        edited = {("1", 10736490), ("1", 109274968), ("22", 30000000), ("1", 109274570)}
        assert {(t.chrom, t.pos) for t in model.terms if not t.from_catalog} == edited

    def test_a_replay_that_disagrees_with_the_manifest_is_refused(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        copy = tmp_path / "m"
        shutil.copytree(compiled["metaprs_edited"], copy)
        manifest = json.loads((copy / "manifest.json").read_text())
        manifest["scoring"]["bound_models"]["metaprs_cad_catalog"]["effective_signature"] = "sha256:" + "0" * 64
        (copy / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ModuleError, match="does not match the compiler's"):
            read_module(copy)

    def test_a_table_that_does_not_hash_to_the_manifest_is_refused(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        copy = tmp_path / "m"
        shutil.copytree(compiled["metaprs_cad"], copy)
        terms = pl.read_parquet(copy / "model_terms.parquet")
        terms.with_columns(pl.col("coefficient") * 2).write_parquet(copy / "model_terms.parquet")
        with pytest.raises(ModuleError, match="does not verify"):
            read_module(copy)

    def test_another_build_is_refused(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        copy = tmp_path / "m"
        shutil.copytree(compiled["hirisplex"], copy)
        manifest = json.loads((copy / "manifest.json").read_text())
        manifest["genome_build"] = "GRCh37"
        (copy / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ModuleError, match="GRCh38 modules only"):
            read_module(copy)

    def test_a_local_model_takes_placement_and_alleles_from_resolution(self, compiled: dict[str, Path]) -> None:
        """The supplement's terms are rsID-only as authored; the compile placed every one."""
        model = read_module(compiled["metaprs_cad"]).models["metaprs_cad_supplement"]
        assert model.link is ModelLink.IDENTITY and model.bound is None
        assert len(model.terms) == 510 and all(t.placed and t.ref for t in model.terms)
        resolution = pl.read_csv(MODULES / "metaprs_cad" / "resolution.csv", schema_overrides={"chrom": pl.Utf8})
        places = {r: (c, s) for r, c, s in resolution.select("rsid", "chrom", "start").iter_rows()}
        assert all(places[t.rsid] == (t.chrom, t.pos) for t in model.terms)
        assert all(t.effect_allele not in t.other_alleles for t in model.terms)
        assert (model.weight_coverage_floor, model.references, model.analytic) == (1.0, [], [])

    def test_references_floor_and_ancestry(self, compiled: dict[str, Path]) -> None:
        module = read_module(compiled["metaprs_edited"])
        local, bound = module.models["metaprs_cad_supplement"], module.models["metaprs_cad_catalog"]
        assert (local.weight_coverage_floor, local.training_ancestry) == (FLOOR, ["EAS"])
        [ref] = local.references
        assert (ref.ancestry, ref.cohort, ref.mean, ref.sd, ref.quantiles) == ("EAS", "CKB", 0.1, 0.3, EAS_QUANTILES)
        [hwe] = local.analytic
        assert (hwe.ancestry, hwe.basis) == ("EAS", "analytic_hwe")
        assert hwe.mean == pytest.approx(sum(2 * 0.3 * t.coefficient for t in local.terms), abs=1e-9)
        # Altered terms are not the published score's (D14): no published reference.
        assert bound.references == []

    def test_multinomial_models_reproduce_the_printed_probabilities(self, compiled: dict[str, Path]) -> None:
        """Built by the reader, then every dose 0: HIrisPlex's workbook numbers (A6)."""
        models = read_module(compiled["hirisplex"]).models
        expected = {
            "hirisplex_eye": {"blue": 0.858156, "intermediate": 0.080703, "brown": 0.061142},
            "hirisplex_hair": {"blond": 0.742506, "brown": 0.217572, "red": 0.001905, "black": 0.038017},
            "hirisplex_hair_shade": {"light": 0.949152, "dark": 0.050848},
        }
        assert set(models) == set(expected)
        for handle, probabilities in expected.items():
            model = models[handle]
            assert model.link is ModelLink.MULTINOMIAL_LOGIT and model.multinomial is not None
            zero = {t.term_key: 0 for t in model.terms}
            got = evaluate_multinomial(model.multinomial, zero).probabilities
            assert got == pytest.approx(probabilities, abs=1e-6)
        eye = models["hirisplex_eye"].multinomial
        assert eye.reference_class == "blue"
        assert {c: e.intercept for c, e in eye.equations.items()} == {"intermediate": -2.3640093, "brown": -2.6415884}

    def test_a_handle_in_another_case_names_the_same_model(self, compiled: dict[str, Path]) -> None:
        """The compiler groups the override under the bound model; the replay must too, or the
        hash gate refuses the module."""
        module = read_module(compiled["metaprs_mixed_case"])
        assert set(module.models) == {"metaprs_cad_catalog", "metaprs_cad_supplement"}
        model = module.models["metaprs_cad_catalog"]
        catalog = {(r["chrom"], r["start"], r["effect_allele"], r["coefficient"]) for r in _catalog_rows().iter_rows(named=True)}
        expected = (catalog - {("1", 10736490, "A", -0.0113)}) | {("1", 10736490, "A", -0.05)}
        assert _terms(model) == expected
        assert model.bound is not None and model.bound.catalog_identical is False

    def test_the_mc1r_insertion_is_placed_as_vcf_writes_it(self, compiled: dict[str, Path]) -> None:
        hair = read_module(compiled["hirisplex"]).models["hirisplex_hair"]
        [ins] = [t for t in hair.terms if t.rsid == "rs312262906"]
        assert (ins.chrom, ins.pos, ins.ref, ins.effect_allele, ins.other_alleles) == ("16", 89919342, "C", "CA", ("C",))


# --- scoring on a public genome ------------------------------------------------------------


def _anton() -> Path:
    from just_prs.normalize import VcfFilterConfig, normalize_vcf

    test_dir = resolve_cache_dir() / "test-data"
    vcf = test_dir / "antonkulaga.vcf"
    if not vcf.exists():
        pytest.skip(f"anton VCF not cached at {vcf}")
    out = test_dir / "antonkulaga_pass_normalized.parquet"
    if not out.exists() or out.stat().st_mtime < vcf.stat().st_mtime:
        normalize_vcf(vcf, out, config=VcfFilterConfig(pass_filters=["PASS", "."]))
    return out


def _positions(model) -> pl.DataFrame:
    rows = sorted({(t.chrom, t.pos) for t in model.terms if t.placed})
    return pl.DataFrame({"chrom": [c for c, _ in rows], "pos": [p for _, p in rows]}, schema={"chrom": pl.Utf8, "pos": pl.Int64})


def _universe():
    path = resolve_cache_dir() / "reference" / "reference_allele_universe.parquet"
    if not path.exists():
        pytest.skip(f"GRCh38 reference-allele universe not cached at {path}")
    return prepare_reference_universe(path, genome_build="GRCh38")


def _catalog_frame() -> pl.LazyFrame:
    return _catalog_rows().select(
        pl.col("chrom").alias("hm_chr"), pl.col("start").alias("hm_pos"), "effect_allele", "other_allele",
        pl.col("coefficient").alias("effect_weight"),
    ).lazy()


class TestIdentityScoring:
    def test_a_bound_identical_model_scores_as_the_catalog_file(self, compiled: dict[str, Path]) -> None:
        """Ground truth: the strict engine on the vendored Catalog CSV, same callable set and universe."""
        anton = _anton()
        module = read_module(compiled["metaprs_cad"])
        model = module.models["metaprs_cad_catalog"]
        positions, universe = _positions(model), _universe()
        [result] = score_module(module, anton, callable_positions=positions, reference_universe=universe,
                                ancestry="EAS", models=["metaprs_cad_catalog"])
        truth = compute_prs_duckdb(vcf_path=anton, scoring_file=_catalog_frame(), genotypes_parquet=anton,
                                   reference_restoration=positions, reference_universe=universe,
                                   scoring_contract=ScoringContract.STRICT)
        assert result.status is ModuleScoreStatus.SCORED
        assert result.prs_result is not None
        assert result.prs_result.score == pytest.approx(truth.score, abs=1e-12)
        assert result.prs_result.variants_matched == truth.variants_matched == 540
        assert result.prs_result.scoring_contract == "strict"
        assert (result.result_id, result.bound_pgs_id, result.catalog_identical) == (
            "module:metaprs_cad/metaprs_cad_catalog", "PGS002262", True)
        assert result.missing_terms == []
        # The module carries no published reference; nothing keyed on PGS002262 is attached.
        assert result.references == []

    def test_below_the_floor_there_is_no_score(self, compiled: dict[str, Path]) -> None:
        """Without the universe the Catalog terms have no REF, so absent loci are missing."""
        anton = _anton()
        module = read_module(compiled["metaprs_cad"])
        positions = _positions(module.models["metaprs_cad_catalog"])
        [result] = score_module(module, anton, callable_positions=positions, models=["metaprs_cad_catalog"])
        truth = compute_prs_duckdb(vcf_path=anton, scoring_file=_catalog_frame(), genotypes_parquet=anton,
                                   reference_restoration=positions, scoring_contract=ScoringContract.STRICT)
        assert truth.weight_mass_coverage < 1.0
        assert result.status is ModuleScoreStatus.COVERAGE_BELOW_FLOOR
        assert (result.prs_result, result.weight_coverage_floor) == (None, 1.0)
        assert result.weight_mass_coverage == pytest.approx(truth.weight_mass_coverage, abs=1e-12)
        assert len(result.missing_terms) == 540 - truth.variants_matched

    def test_a_local_model_scores_from_its_own_references(self, compiled: dict[str, Path]) -> None:
        anton = _anton()
        module = read_module(compiled["metaprs_edited"])
        model = module.models["metaprs_cad_supplement"]
        [result] = score_module(module, anton, callable_positions=_positions(model), ancestry="EAS",
                                models=["metaprs_cad_supplement"])
        assert result.status is ModuleScoreStatus.SCORED and result.prs_result is not None
        score = result.prs_result.score
        by_basis = {r.basis: r.percentile for r in result.references}
        # A cohort's quantiles and its mean/SD are one reference: the bracket (A7, never a
        # normal CDF where quantiles are published), with the z-score from the mean/SD.
        assert set(by_basis) == {"published_quantiles", "analytic_hwe"}
        bracket = by_basis["published_quantiles"]
        below = [lv for lv, value in EAS_QUANTILES if value < score]
        above = [lv for lv, value in EAS_QUANTILES if value > score]
        assert bracket.percentile is None
        assert bracket.percentile_lower == pytest.approx(100 * max(below, default=0.0))
        assert bracket.percentile_upper == pytest.approx(100 * min(above, default=1.0))
        assert bracket.z_score == pytest.approx((score - 0.1) / 0.3)
        [hwe] = model.analytic
        assert by_basis["analytic_hwe"].z_score == pytest.approx((score - hwe.mean) / hwe.sd)
        assert by_basis["analytic_hwe"].method == "theoretical"

    def test_references_follow_the_samples_ancestry_only(self, compiled: dict[str, Path]) -> None:
        anton = _anton()
        module = read_module(compiled["metaprs_edited"])
        positions = _positions(module.models["metaprs_cad_supplement"])
        for ancestry in ("EUR", None):
            [result] = score_module(module, anton, callable_positions=positions, ancestry=ancestry,
                                    models=["metaprs_cad_supplement"])
            assert result.status is ModuleScoreStatus.SCORED
            assert result.references == []

    def test_a_partial_sum_is_labelled_and_published_references_withheld(self, compiled: dict[str, Path]) -> None:
        """No callable set: present calls only, between the floor and full coverage."""
        anton = _anton()
        module = read_module(compiled["metaprs_edited"])
        [result] = score_module(module, anton, ancestry="EAS", models=["metaprs_cad_supplement"])
        coverage = result.weight_mass_coverage
        assert coverage is not None and FLOOR <= coverage < 1.0
        assert result.status is ModuleScoreStatus.PARTIAL and result.prs_result is not None
        assert result.prs_result.weight_mass_matched == pytest.approx(
            coverage * sum(abs(t.coefficient) for t in module.models["metaprs_cad_supplement"].terms))
        assert result.missing_terms
        published = [r.percentile for r in result.references]
        assert published and all(p.percentile is None and p.percentile_lower is None and not p.reliable for p in published)
        # The analytic reference describes the full score: below it, none.
        assert all(r.basis != "analytic_hwe" for r in result.references)

    def test_an_altered_bound_model_gets_no_published_reference(self, compiled: dict[str, Path]) -> None:
        anton = _anton()
        module = read_module(compiled["metaprs_edited"])
        model = module.models["metaprs_cad_catalog"]
        [result] = score_module(module, anton, callable_positions=_positions(model), reference_universe=_universe(),
                                ancestry="EAS", models=["metaprs_cad_catalog"])
        assert result.catalog_identical is False
        assert result.references == []
        # Ground truth: the Catalog CSV with the five overrides applied by hand. The new key
        # 22:30000000 states its own REF (A), so inside the set it is a callable A/A, dose 0.
        base = _catalog_rows().select(
            pl.col("chrom").alias("hm_chr"), pl.col("start").alias("hm_pos"), "effect_allele", "other_allele",
            pl.col("coefficient").alias("effect_weight"), pl.lit(None, dtype=pl.Utf8).alias("reference_allele"),
        )
        edits = {(10736490, "A"): -0.05, (109274968, "T"): -0.2}
        hand = base.filter(pl.col("hm_pos") != 10736809).with_columns(
            pl.struct("hm_pos", "effect_allele")
            .map_elements(lambda r: edits.get((r["hm_pos"], r["effect_allele"])), return_dtype=pl.Float64)
            .fill_null(pl.col("effect_weight"))
            .alias("effect_weight")
        )
        hand = pl.concat([hand, pl.DataFrame(
            {"hm_chr": ["22"], "hm_pos": [30000000], "effect_allele": ["G"], "other_allele": ["A"],
             "effect_weight": [0.1], "reference_allele": ["A"]},
            schema=hand.schema,
        )])
        truth = compute_prs_duckdb(vcf_path=anton, scoring_file=hand.lazy(), genotypes_parquet=anton,
                                   reference_restoration=_positions(model), reference_universe=_universe(),
                                   scoring_contract=ScoringContract.STRICT)
        assert result.status is ModuleScoreStatus.SCORED and result.prs_result is not None
        assert result.prs_result.score == pytest.approx(truth.score, abs=1e-12)
        assert result.prs_result.variants_matched == truth.variants_matched == 540


def _independent_doses(model, anton: Path, callable_set: bool) -> dict[tuple[str, str], int | None]:
    """Doses read straight from the genotypes: count the effect allele in the call."""
    places = {(t.chrom, t.pos) for t in model.terms}
    wanted = pl.DataFrame({"chrom": [c for c, _ in places], "pos": [p for _, p in places]},
                          schema={"chrom": pl.Utf8, "pos": pl.Int64})
    calls = (
        pl.scan_parquet(anton)
        .join(wanted.lazy(), on=["chrom", "pos"], how="semi")
        .select("chrom", "pos", "ref", "alt", "genotype")
        .collect()
    )
    by_place: dict[tuple[str, int], list] = {}
    for row in calls.iter_rows(named=True):
        by_place.setdefault((row["chrom"], row["pos"]), []).append(row)
    doses: dict[tuple[str, str], int | None] = {}
    for t in model.terms:
        records = [r for r in by_place.get((t.chrom, t.pos), [])
                   if t.effect_allele in [r["ref"], *r["alt"].split(",")] or set(t.other_alleles) & {r["ref"], *r["alt"].split(",")}]
        if records:
            assert len(records) == 1, (t, records)
            doses[t.term_key] = sum(1 for a in records[0]["genotype"] if a == t.effect_allele)
        elif callable_set:
            doses[t.term_key] = 2 if t.effect_allele == t.ref else 0
        else:
            doses[t.term_key] = None
    return doses


class TestMultinomialScoring:
    def test_probabilities_from_an_independent_read_of_the_genome(self, compiled: dict[str, Path]) -> None:
        anton = _anton()
        module = read_module(compiled["hirisplex"])
        positions = pl.concat([_positions(m) for m in module.models.values()]).unique()
        results = {r.model: r for r in score_module(module, anton, callable_positions=positions, ancestry="EUR")}
        for handle, model in module.models.items():
            result = results[handle]
            truth = evaluate_multinomial(model.multinomial, _independent_doses(model, anton, callable_set=True))
            assert result.status is ModuleScoreStatus.COMPLETE, result.missing_terms
            assert result.prediction is not None and truth.complete
            assert result.prediction.probabilities == pytest.approx(truth.probabilities, abs=1e-12)
            assert result.prs_result is None and result.references == []

    def test_without_a_callable_set_absent_loci_are_missing(self, compiled: dict[str, Path]) -> None:
        anton = _anton()
        module = read_module(compiled["hirisplex"])
        for result in score_module(module, anton):
            model = module.models[result.model]
            truth = _independent_doses(model, anton, callable_set=False)
            missing = sorted(key for key, dose in truth.items() if dose is None)
            assert sorted(result.missing_terms) == missing
            assert result.status is (ModuleScoreStatus.INCOMPLETE if missing else ModuleScoreStatus.COMPLETE)
            if missing:
                assert result.prediction is not None and result.prediction.probabilities is None


# --- synthetic genomes: the paths anton does not reach -------------------------------------


_VCF_HEADER = """##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##contig=<ID=1,length=248956422>
##contig=<ID=9,length=138394717>
##contig=<ID=11,length=135086622>
##contig=<ID=16,length=90338345>
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample
"""

FLIP_SITE = ("1", 10736490)
"""rs17035646, a Catalog row of PGS002262 given as A/G; the synthetic sample's record holds its
complement, C>T, as a reverse-strand row's site does (#16)."""


def _genome(tmp_path: Path, name: str, rows: list[str]) -> Path:
    """A variant-only genome written as a VCF and normalized by the real pipeline."""
    from just_prs.normalize import VcfFilterConfig, normalize_vcf

    tmp_path.mkdir(parents=True, exist_ok=True)
    vcf = tmp_path / f"{name}.vcf"
    vcf.write_text(_VCF_HEADER + "".join(r + "\n" for r in rows))
    return normalize_vcf(vcf, tmp_path / f"{name}.parquet", config=VcfFilterConfig(pass_filters=["PASS", "."]))


def _flip_genome(tmp_path: Path) -> Path:
    chrom, pos = FLIP_SITE
    return _genome(tmp_path, "flip", [f"{chrom}\t{pos}\t.\tC\tT\t50\tPASS\t.\tGT\t1/1"])


def _flip_table(pgs_id: str = "PGS002262") -> pl.DataFrame:
    """One flip row keyed by the alleles as the Catalog file gives them, not as the reader built them."""
    [row] = _catalog_rows().filter((pl.col("chrom") == FLIP_SITE[0]) & (pl.col("start") == FLIP_SITE[1])).iter_rows(named=True)
    assert (row["effect_allele"], row["other_allele"]) == ("A", "G")
    return pl.DataFrame(
        {"pgs_id": [pgs_id], "chrom": [row["chrom"]], "pos": [row["start"]], "effect_allele": [row["effect_allele"]],
         "other_allele": [row["other_allele"]], "flipped_effect_allele": ["T"], "flipped_other_allele": ["C"]},
        schema={"pgs_id": pl.Utf8, "chrom": pl.Utf8, "pos": pl.Int64, "effect_allele": pl.Utf8, "other_allele": pl.Utf8,
                "flipped_effect_allele": pl.Utf8, "flipped_other_allele": pl.Utf8},
    )


def _synthetic_universe(rows: pl.DataFrame):
    """A REF for every Catalog position: the effect allele on even rows, the other on odd ones;
    the flip site's REF as the panel writes it (C)."""
    refs = [
        "C" if (r["chrom"], r["start"]) == FLIP_SITE else (r["effect_allele"] if i % 2 == 0 else r["other_allele"])
        for i, r in enumerate(rows.iter_rows(named=True))
    ]
    frame = pl.DataFrame({"chrom": rows["chrom"], "pos": rows["start"], "ref": refs, "ref_source": ["panel"] * rows.height})
    return prepare_reference_universe(frame, genome_build="GRCh38"), dict(zip(zip(rows["chrom"], rows["start"]), refs))


class TestStrandFlipsOnABoundModel:
    """A bound model's Catalog-kept row takes that score's flips (`_model_flips`) and its dose
    is mapped back to the term through the complement (`_term_statuses`).

    Without the flip the row still matches: the engines score an SNV row from any SNV record
    at its position, counting the effect base (`vcf.allele_compatible_expr`), so A/G against a
    T/T call is observed with dose 0, not missing. The flip is what turns that 0 into 2."""

    def _bound_full(self, compiled: dict[str, Path], tmp_path: Path, name: str, flips: pl.DataFrame | None):
        genome = _flip_genome(tmp_path)
        module = read_module(compiled[name])
        model = module.models["metaprs_cad_catalog"]
        universe, refs = _synthetic_universe(_catalog_rows())
        [result] = score_module(module, genome, callable_positions=_positions(model), reference_universe=universe,
                                strand_flips=flips, models=["metaprs_cad_catalog"])
        return genome, model, universe, refs, result

    def test_a_flipped_catalog_row_scores_its_complement(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        genome, model, universe, refs, result = self._bound_full(compiled, tmp_path, "metaprs_cad", _flip_table())
        assert result.status is ModuleScoreStatus.SCORED, result.missing_terms
        assert result.prs_result is not None and result.prs_result.variants_strand_flipped == 1
        rows = _catalog_rows()
        # By hand: the flipped row is T/T at a C>T site, dose 2; every other row is absent inside
        # the callable set, so 2 copies where the universe's REF is its effect allele, else 0.
        by_hand = sum(
            r["coefficient"] * (2 if (r["chrom"], r["start"]) == FLIP_SITE or refs[(r["chrom"], r["start"])] == r["effect_allele"] else 0)
            for r in rows.iter_rows(named=True)
        )
        assert result.prs_result.score == pytest.approx(by_hand, abs=1e-12)
        # And the strict engine on the Catalog file with that row already complemented, no flips.
        hand = _catalog_frame().with_columns(
            pl.when(pl.col("hm_pos") == FLIP_SITE[1]).then(pl.lit("T")).otherwise(pl.col("effect_allele")).alias("effect_allele"),
            pl.when(pl.col("hm_pos") == FLIP_SITE[1]).then(pl.lit("C")).otherwise(pl.col("other_allele")).alias("other_allele"),
        )
        truth = compute_prs_duckdb(vcf_path=genome, scoring_file=hand, genotypes_parquet=genome,
                                   reference_restoration=_positions(model), reference_universe=universe,
                                   scoring_contract=ScoringContract.STRICT)
        assert result.prs_result.score == pytest.approx(truth.score, abs=1e-12)
        # Without the table the row reads the T/T call as no A: the score loses its two copies.
        *_, plain = self._bound_full(compiled, tmp_path / "plain", "metaprs_cad", None)
        [flip_term] = [t for t in model.terms if (t.chrom, t.pos) == FLIP_SITE]
        assert plain.status is ModuleScoreStatus.SCORED and plain.prs_result is not None
        assert plain.prs_result.variants_strand_flipped == 0
        assert plain.prs_result.score == pytest.approx(by_hand - 2 * flip_term.coefficient, abs=1e-12)

    def test_the_flipped_terms_dose_is_mapped_back_to_its_term(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        """Present calls only: below the floor, so each term's status comes from `_term_statuses`,
        which must find the flipped row (effect T) under the term's own allele (A)."""
        genome = _flip_genome(tmp_path)
        module = read_module(compiled["metaprs_cad"])
        model = module.models["metaprs_cad_catalog"]
        total = sum(abs(t.coefficient) for t in model.terms)
        [flip_term] = [t for t in model.terms if (t.chrom, t.pos) == FLIP_SITE]
        assert flip_term.from_catalog
        [result] = score_module(module, genome, strand_flips=_flip_table(), models=["metaprs_cad_catalog"])
        assert result.status is ModuleScoreStatus.COVERAGE_BELOW_FLOOR
        assert flip_term.term_key not in result.missing_terms
        assert sorted(result.missing_terms) == sorted(t.term_key for t in model.terms if t is not flip_term)
        assert result.weight_mass_coverage == pytest.approx(abs(flip_term.coefficient) / total, abs=1e-12)

    def test_an_overridden_term_and_a_modules_own_term_take_no_flip(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        edited = read_module(compiled["metaprs_edited"])
        [overridden] = [t for t in edited.models["metaprs_cad_catalog"].terms if (t.chrom, t.pos) == FLIP_SITE]
        assert not overridden.from_catalog and overridden.coefficient == -0.05
        _, _, _, _, flipped = self._bound_full(compiled, tmp_path / "a", "metaprs_edited", _flip_table())
        _, _, _, _, plain = self._bound_full(compiled, tmp_path / "b", "metaprs_edited", None)
        assert flipped.status is plain.status is ModuleScoreStatus.SCORED
        assert flipped.prs_result.variants_strand_flipped == 0
        assert flipped.prs_result.score == pytest.approx(plain.prs_result.score, abs=1e-12)
        # The supplement is the module's own model: a table keyed by its bound score changes nothing.
        genome = _flip_genome(tmp_path / "c")
        own = read_module(compiled["metaprs_cad"])
        supplement = own.models["metaprs_cad_supplement"]
        [with_table] = score_module(own, genome, callable_positions=_positions(supplement), strand_flips=_flip_table(),
                                    models=["metaprs_cad_supplement"])
        [without] = score_module(own, genome, callable_positions=_positions(supplement), models=["metaprs_cad_supplement"])
        assert with_table.status is without.status is ModuleScoreStatus.SCORED
        assert with_table.prs_result.variants_strand_flipped == 0
        assert with_table.prs_result.score == pytest.approx(without.prs_result.score, abs=1e-12)


MC1R_INSERTION = ("16", 89919342, "C", "CA")


def _hair_doses(model, insertion_dose: int) -> dict:
    """Every hair term absent inside the callable set (2 copies where its effect allele is the
    REF), the MC1R insertion as given."""
    return {
        t.term_key: insertion_dose if (t.chrom, t.pos) == MC1R_INSERTION[:2] else (2 if t.effect_allele == t.ref else 0)
        for t in model.terms
    }


class TestAnIndelMatchedToASampleRecord:
    def test_a_heterozygous_carrier_of_the_mc1r_insertion(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        chrom, pos, ref, alt = MC1R_INSERTION
        genome = _genome(tmp_path, "mc1r", [f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t50\tPASS\t.\tGT\t0/1"])
        module = read_module(compiled["hirisplex"])
        hair = module.models["hirisplex_hair"]
        [insertion] = [t for t in hair.terms if (t.chrom, t.pos) == (chrom, pos)]
        assert (insertion.ref, insertion.effect_allele) == (ref, alt)
        [result] = score_module(module, genome, callable_positions=_positions(hair), models=["hirisplex_hair"])
        assert result.status is ModuleScoreStatus.COMPLETE, result.missing_terms
        carrier = evaluate_multinomial(hair.multinomial, _hair_doses(hair, 1))
        non_carrier = evaluate_multinomial(hair.multinomial, _hair_doses(hair, 0))
        assert result.prediction is not None
        assert result.prediction.probabilities == pytest.approx(carrier.probabilities, abs=1e-12)
        assert carrier.probabilities["red"] != pytest.approx(non_carrier.probabilities["red"], abs=1e-3)
        # Present calls only: the insertion is observed; every other hair term is missing.
        [present] = score_module(module, genome, models=["hirisplex_hair"])
        assert present.status is ModuleScoreStatus.INCOMPLETE
        assert sorted(present.missing_terms) == sorted(t.term_key for t in hair.terms if t is not insertion)


class TestAnUnplacedTerm:
    def test_it_is_always_missing_and_counts_in_the_denominator(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        genome = _genome(tmp_path, "mc1r", ["16\t89919342\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1"])
        module = read_module(compiled["metaprs_unplaced"])
        model = module.models["metaprs_cad_supplement"]
        rsid, effect, coefficient = UNPLACED
        [unplaced] = [t for t in model.terms if t.rsid == rsid]
        assert not unplaced.placed and unplaced.term_key == (rsid, effect)
        assert all(t.ref for t in model.terms if t.placed)
        total = sum(abs(t.coefficient) for t in model.terms)
        # Every placed position callable: each placed term is a callable reference, the unplaced one missing.
        [result] = score_module(module, genome, callable_positions=_positions(model), models=["metaprs_cad_supplement"])
        assert result.missing_terms == [unplaced.term_key]
        assert result.weight_mass_coverage == pytest.approx(1 - coefficient / total, abs=1e-12)
        assert (result.status, result.weight_coverage_floor, result.prs_result) == (
            ModuleScoreStatus.COVERAGE_BELOW_FLOOR, 1.0, None)


# --- the CLI: prs module score -------------------------------------------------------------


def _run_cli(*args: str):
    from typer.testing import CliRunner

    from just_prs.cli import app

    return CliRunner().invoke(app, ["module", "score", *args])


class TestModuleCli:
    def test_the_json_is_the_readers_result_keyed_by_the_result_id(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        """Through a VCF: a call that failed its FILTER is dropped and its position is not callable,
        so its term is missing, never read as reference inside the BED."""
        module = read_module(compiled["hirisplex"])
        hair = module.models["hirisplex_hair"]
        failed = next(t for t in hair.terms if (t.chrom, t.pos) != MC1R_INSERTION[:2] and len(t.ref or "") == 1
                      and len(t.effect_allele) == 1)
        alt = failed.effect_allele if failed.effect_allele != failed.ref else failed.other_alleles[0]
        rows = ["16\t89919342\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1",
                f"{failed.chrom}\t{failed.pos}\t.\t{failed.ref}\t{alt}\t3\tLowQual\t.\tGT\t0/1"]
        rows.sort(key=lambda r: (int(r.split("\t")[0]), int(r.split("\t")[1])))
        pass_genome = _genome(tmp_path / "direct", "s", rows)  # normalized with PASS, as the CLI scores
        vcf = tmp_path / "direct" / "s.vcf"
        bed = tmp_path / "callable.bed"
        # One base per hair position, as a BED writes it: [pos - 1, pos).
        bed.write_text("".join(f"chr{c}\t{p - 1}\t{p}\n" for c, p in sorted({(t.chrom, t.pos) for t in hair.terms})))
        out = tmp_path / "out.json"
        run = _run_cli(str(compiled["hirisplex"]), "--vcf", str(vcf), "--callable-positions", str(bed),
                       "--model", "HIRISPLEX_Hair", "--no-strand-flips", "-o", str(out), "--cache-dir", str(tmp_path / "c"))
        assert run.exit_code == 0, run.output
        callable_set = _positions(hair).filter(~((pl.col("chrom") == failed.chrom) & (pl.col("pos") == failed.pos)))
        [direct] = score_module(module, pass_genome, callable_positions=callable_set, models=["hirisplex_hair"])
        assert direct.status is ModuleScoreStatus.INCOMPLETE and direct.missing_terms == [failed.term_key]
        assert json.loads(out.read_text()) == {direct.result_id: direct.model_dump(mode="json")}

    def test_a_bed_region_is_zero_based_and_half_open(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        from just_prs.module_cli import callable_positions

        module = read_module(compiled["hirisplex"])
        chrom, pos = "16", 89919342
        cases = {
            f"chr{chrom}\t{pos - 1}\t{pos}\n": [(chrom, pos)],   # the base itself
            f"{chrom}\t{pos}\t{pos + 5}\n": [],                  # starts after it
            f"{chrom}\t{pos - 10}\t{pos - 1}\n": [],             # ends before it
        }
        for i, (line, expected) in enumerate(cases.items()):
            bed = tmp_path / f"r{i}.bed"
            bed.write_text("# callable\n" + line)
            got = callable_positions(bed, module)
            assert list(zip(got["chrom"], got["pos"])) == expected, line
        # What real callable BEDs carry: track/browser/comment lines, extra columns (mosdepth's
        # CALLABLE), overlapping regions, gzip.
        import gzip

        real = (f"track name=callable\nbrowser position chr{chrom}:1-2\n#c\n"
                f"chr{chrom}\t{pos - 50}\t{pos + 50}\tCALLABLE\t9\nchr{chrom}\t{pos - 5}\t{pos + 5}\tCALLABLE\n")
        (tmp_path / "real.bed").write_text(real)
        (tmp_path / "real.bed.gz").write_bytes(gzip.compress(real.encode()))
        for name in ("real.bed", "real.bed.gz"):
            got = callable_positions(tmp_path / name, module)
            assert list(zip(got["chrom"], got["pos"])) == [(chrom, pos)], name
        table = tmp_path / "positions.tsv"
        table.write_text(f"chrom\tpos\nchr{chrom}\t{pos}\n1\t1\n")
        got = callable_positions(table, module)
        assert list(zip(got["chrom"], got["pos"])) == [(chrom, pos)]

    def test_a_grch37_genome_is_refused(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        vcf = tmp_path / "grch37.vcf"
        vcf.write_text(
            "##fileformat=VCFv4.2\n##reference=GRCh37\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            "##contig=<ID=1,length=249250621>\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n"
            "1\t10736490\t.\tC\tT\t50\tPASS\t.\tGT\t0/1\n"
        )
        run = _run_cli(str(compiled["hirisplex"]), "--vcf", str(vcf), "--no-strand-flips", "--cache-dir", str(tmp_path))
        assert run.exit_code == 1
        assert "GRCh37" in run.output and "Lift" in run.output

    def test_a_folder_without_a_manifest_is_refused(self, tmp_path: Path) -> None:
        genome = _genome(tmp_path, "mc1r", ["16\t89919342\t.\tC\tCA\t50\tPASS\t.\tGT\t0/1"])
        run = _run_cli(str(tmp_path), "--vcf", str(genome), "--no-strand-flips", "--cache-dir", str(tmp_path))
        assert run.exit_code == 1 and "manifest.json" in run.output


# --- the compiler's reference examples for score readers (RM681, just-dna-compiler 0.14.2; compiled by 0.15.3) ---


OVERRIDE_SITE = ("9", 22096056)
"""rs10757274: the one term metaprs_cad_override replaces (Catalog G 0.171, override G 0.1712)."""
RS334_SITE = ("11", 5227002)


def _manifest_binding(path: Path) -> dict:
    return json.loads((path / "manifest.json").read_text())["scoring"]["bound_models"]["metaprs_cad_catalog"]


class TestReferenceExamples:
    """The two examples the compiler added for readers like this one (its RM681): a bound model
    whose local row shares the Catalog binding's handle, and a model with a published score
    distribution (mean, SD and quantiles of one pooled cohort, no ancestry)."""

    def test_the_bound_override_replaces_one_catalog_term(self, compiled: dict[str, Path]) -> None:
        model = read_module(compiled["metaprs_cad_override"]).models["metaprs_cad_catalog"]
        assert model.bound is not None
        assert (model.bound.catalog_identical, model.bound.alteration) == (False, 1)
        # The Catalog base is the same score; only the effective terms moved.
        original, edited = _manifest_binding(compiled["metaprs_cad"]), _manifest_binding(compiled["metaprs_cad_override"])
        assert original["scoring_digest"] == edited["scoring_digest"]
        assert original["effective_signature"] != edited["effective_signature"]
        base = {(c, s, e): w for c, s, e, w in _catalog_rows().select("chrom", "start", "effect_allele", "coefficient").iter_rows()}
        assert base[(*OVERRIDE_SITE, "G")] == 0.171
        expected = {**base, (*OVERRIDE_SITE, "G"): 0.1712}
        assert {(t.chrom, t.pos, t.effect_allele): t.coefficient for t in model.terms} == expected
        assert {(t.chrom, t.pos) for t in model.terms if not t.from_catalog} == {OVERRIDE_SITE}

    def test_each_copy_counts_once_at_the_replacement_weight(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        """Ground truth: the same genome under the unedited module. Every other term scores alike,
        so the two scores differ by two copies times the change of weight."""
        chrom, pos = OVERRIDE_SITE
        genome = _genome(tmp_path, "override", [f"{chrom}\t{pos}\t.\tA\tG\t50\tPASS\t.\tGT\t1/1"])
        universe, _ = _synthetic_universe(_catalog_rows())
        scores = {}
        for name in ("metaprs_cad", "metaprs_cad_override"):
            module = read_module(compiled[name])
            model = module.models["metaprs_cad_catalog"]
            [result] = score_module(module, genome, callable_positions=_positions(model), reference_universe=universe,
                                    ancestry="EAS", models=["metaprs_cad_catalog"])
            assert result.status is ModuleScoreStatus.SCORED and result.prs_result is not None
            assert result.prs_result.variants_matched == 540
            assert result.references == []
            scores[name] = (result.prs_result.score, result.catalog_identical)
        assert scores["metaprs_cad"][1] is True and scores["metaprs_cad_override"][1] is False
        assert scores["metaprs_cad_override"][0] - scores["metaprs_cad"][0] == pytest.approx(2 * (0.1712 - 0.171), abs=1e-12)

    def test_a_pooled_cohorts_distribution_is_read_whole(self, compiled: dict[str, Path]) -> None:
        model = read_module(compiled["rs334_dosage"]).models["rs334_dosage"]
        assert model.link is ModelLink.IDENTITY and model.bound is None
        [term] = model.terms
        assert ((term.chrom, term.pos), term.ref, term.effect_allele, term.coefficient) == (RS334_SITE, "T", "A", 1.0)
        refs = pl.read_csv(MODULES / "rs334_dosage" / "score_references.csv")
        stat = {s: v for s, v in refs.filter(pl.col("level").is_null()).select("statistic", "value").iter_rows()}
        [ref] = model.references
        assert (ref.ancestry, ref.cohort) == (None, "gnomAD v4.1 joint")
        assert (ref.mean, ref.sd) == (stat["mean"], stat["sd"])
        assert ref.quantiles == [(0.5, 0.0), (0.999, 1.0)]

    def test_the_dosage_quantiles_bracket_each_copy_count(self, compiled: dict[str, Path]) -> None:
        """A discrete score sits on its quantiles: bounded by the neighbouring levels (A7)."""
        from just_prs.prs_catalog import published_percentile

        [ref] = read_module(compiled["rs334_dosage"]).models["rs334_dosage"].references
        brackets = {}
        for dose in (0.0, 1.0, 2.0):
            pct = published_percentile(dose, mean=ref.mean, std=ref.sd, quantiles=ref.quantiles, weight_mass_coverage=1.0)
            assert pct.percentile is None
            assert pct.z_score == pytest.approx((dose - ref.mean) / ref.sd)
            brackets[dose] = (pct.percentile_lower, pct.percentile_upper)
        assert brackets == {0.0: (0.0, 99.9), 1.0: (50.0, 100.0), 2.0: (99.9, 100.0)}

    @pytest.mark.parametrize("ancestry", ["multi", "MULTI", "EUR"])
    def test_a_cohort_marked_multi_is_placed_for_no_ancestry(self, compiled: dict[str, Path], tmp_path: Path, ancestry: str) -> None:
        """Format 0.16 (RM732) writes ``multi`` for a pooled cohort; a caller naming it gets no reference either."""
        chrom, pos = RS334_SITE
        genome = _genome(tmp_path, "rs334", [f"{chrom}\t{pos}\t.\tT\tA\t50\tPASS\t.\tGT\t0/1"])
        module = read_module(compiled["rs334_dosage"])
        model = module.models["rs334_dosage"]
        [ref] = model.references
        pooled = model.model_copy(update={"references": [ref.model_copy(update={"ancestry": "multi"})]})
        module = module.model_copy(update={"models": {"rs334_dosage": pooled}})
        [result] = score_module(module, genome, ancestry=ancestry)
        assert result.prs_result is not None
        assert result.references == []

    @pytest.mark.parametrize("ancestry", ["AFR", "EUR", None])
    def test_a_pooled_reference_is_placed_for_no_ancestry(self, compiled: dict[str, Path], tmp_path: Path, ancestry: str | None) -> None:
        """References are of exactly the sample's ancestry; a cohort that states none matches no
        sample. The rule held while the person decides on a pooled cohort (desk question)."""
        chrom, pos = RS334_SITE
        genome = _genome(tmp_path, "rs334", [f"{chrom}\t{pos}\t.\tT\tA\t50\tPASS\t.\tGT\t0/1"])
        module = read_module(compiled["rs334_dosage"])
        [result] = score_module(module, genome, ancestry=ancestry)
        assert result.status is ModuleScoreStatus.SCORED and result.prs_result is not None
        assert (result.prs_result.score, result.weight_mass_coverage) == (1.0, 1.0)
        assert result.references == []


CONSTANT = 1.012
"""A coat-colour score's published start (Slavney 2021, just-dna-compiler RM757)."""


def _with_constant_rows(src: Path, dst: Path, handle: str, rows: list[dict], keep_terms: bool = True) -> Path:
    """A compiled module given ``covariate=constant`` rows and rehashed.

    The compiler accepts such a row from 0.16 on; until the dev pin has it, the row is written
    into the compiled ``model_terms.parquet`` as RM757 describes it."""
    from just_dna_format.integrity import artifact_digest, file_entry
    from just_dna_format.manifest import read_manifest

    shutil.copytree(src, dst)
    table = dst / "model_terms.parquet"
    terms = pl.read_parquet(table)
    blank = dict.fromkeys(terms.columns)
    if "module" in blank:
        blank["module"] = terms["module"][0]
    extra = pl.DataFrame([{**blank, "model": handle, "covariate": "constant", **row} for row in rows], schema=terms.schema)
    if not keep_terms:
        terms = terms.filter(pl.col("model") != handle)
    pl.concat([terms, extra]).write_parquet(table)
    raw = json.loads((dst / "manifest.json").read_text())
    entry = file_entry(dst, table.name)
    for item in raw["artifact"]["files"]:
        if item["name"] == "model_terms.parquet":
            item.update(json.loads(entry.model_dump_json(exclude_none=True)))
    (dst / "manifest.json").write_text(json.dumps(raw))
    raw["artifact"]["digest"] = artifact_digest(read_manifest(dst / "manifest.json").artifact.files)
    (dst / "manifest.json").write_text(json.dumps(raw))
    return dst


class TestAnIdentityModelsStartingValue:
    """RM757: the constant is in the score and the means, never in an SD or in coverage."""

    LOCAL = "metaprs_cad_supplement"

    def _both(self, compiled: dict[str, Path], tmp_path: Path, **kwargs):
        plain = read_module(compiled["metaprs_edited"])
        shifted = read_module(_with_constant_rows(
            compiled["metaprs_edited"], tmp_path / "m", self.LOCAL, [{"coefficient": CONSTANT}]))
        model = plain.models[self.LOCAL]
        first = model.terms[0]
        genome = _genome(tmp_path, "one", [
            f"{first.chrom}\t{first.pos}\t.\t{first.ref}\t"
            f"{first.effect_allele if first.effect_allele != first.ref else first.other_alleles[0]}"
            "\t50\tPASS\t.\tGT\t0/1"])
        out = [score_module(m, genome, ancestry="EAS", models=[self.LOCAL], **kwargs)[0] for m in (plain, shifted)]
        return model, shifted.models[self.LOCAL], *out

    def test_the_score_and_its_means_move_and_nothing_else(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        positions = _positions(read_module(compiled["metaprs_edited"]).models[self.LOCAL])
        model, shifted, base, moved = self._both(compiled, tmp_path, callable_positions=positions)
        assert (shifted.constant, moved.constant, base.constant) == (CONSTANT, CONSTANT, 0.0)
        assert shifted.terms == model.terms
        assert base.status is moved.status is ModuleScoreStatus.SCORED
        assert moved.weight_mass_coverage == pytest.approx(base.weight_mass_coverage, abs=1e-12)
        a, b = base.prs_result, moved.prs_result
        assert a is not None and b is not None and a.theoretical_mean is not None
        assert b.score == pytest.approx(a.score + CONSTANT, abs=1e-12)
        assert b.theoretical_mean == pytest.approx(a.theoretical_mean + CONSTANT, abs=1e-12)
        same = {"score", "theoretical_mean"}
        # DuckDB sums rows in no fixed order, so two runs may differ in a float's last digit.
        left, right = a.model_dump(exclude=same), b.model_dump(exclude=same)
        for field, value in left.items():
            assert right[field] == (pytest.approx(value, abs=1e-9) if isinstance(value, float) else value), field
        before = {r.basis: r.percentile for r in base.references}
        after = {r.basis: r.percentile for r in moved.references}
        assert set(before) == set(after) == {"published_quantiles", "analytic_hwe"}
        # The analytic mean moves with the score: same place. A published one already includes the
        # constant, so it stays put and the score is read against it as it stands.
        assert after["analytic_hwe"].z_score == pytest.approx(before["analytic_hwe"].z_score, abs=1e-9)
        assert after["published_quantiles"].z_score == pytest.approx((b.score - 0.1) / 0.3)

    def test_an_analytic_mean_that_already_has_the_constant_is_not_given_it_twice(
        self, compiled: dict[str, Path], tmp_path: Path
    ) -> None:
        from just_prs.module_reader import _analytic_mean

        module = read_module(_with_constant_rows(
            compiled["metaprs_edited"], tmp_path / "m", self.LOCAL, [{"coefficient": CONSTANT}]))
        model = module.models[self.LOCAL]
        [hwe] = model.analytic
        included = hwe.model_copy(update={"mean": hwe.mean + CONSTANT})
        expected = pytest.approx(hwe.mean + CONSTANT, abs=1e-9)
        assert _analytic_mean(model, hwe) == expected
        assert _analytic_mean(model, included) == expected

    def test_a_partial_sum_starts_from_it_and_coverage_does_not_count_it(
        self, compiled: dict[str, Path], tmp_path: Path
    ) -> None:
        """One present call of 510 terms: below the floor with or without the constant."""
        _, _, base, moved = self._both(compiled, tmp_path)
        assert base.status is moved.status is ModuleScoreStatus.COVERAGE_BELOW_FLOOR
        assert moved.weight_mass_coverage == pytest.approx(base.weight_mass_coverage, abs=1e-12)
        assert moved.missing_terms == base.missing_terms and moved.prs_result is None

    @pytest.mark.parametrize(("rows", "keep_terms", "message"), [
        ([{"coefficient": 1.0}, {"coefficient": 2.0}], True, "2 starting values"),
        ([{"coefficient": 1.0}], False, "no locus term"),
        ([{"coefficient": 1.0, "phenotype": "x"}], True, "names a phenotype"),
    ], ids=["two", "alone", "phenotype"])
    def test_what_the_format_refuses_is_refused(
        self, compiled: dict[str, Path], tmp_path: Path, rows: list[dict], keep_terms: bool, message: str
    ) -> None:
        path = _with_constant_rows(compiled["metaprs_edited"], tmp_path / "m", self.LOCAL, rows, keep_terms)
        with pytest.raises(ModuleError, match=message):
            read_module(path)

    def test_a_bound_model_takes_none(self, compiled: dict[str, Path], tmp_path: Path) -> None:
        path = _with_constant_rows(
            compiled["metaprs_edited"], tmp_path / "m", "metaprs_cad_catalog", [{"coefficient": 1.0}])
        with pytest.raises(ModuleError, match="takes only locus terms with no phenotype"):
            read_module(path)
