"""Offline tests for Level-1 sample genetic-ancestry inference.

All synthetic + local — no plink2, no network, no reference panel. The plink2 build
path is validated separately by the pipeline (``check_ancestry_model_valid`` + a real
``pipeline ancestry-model`` run), not here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from just_prs import PRSCatalog
from just_prs.prs_catalog import _broad_to_superpop

RNG = np.random.default_rng(7)
_GT = {0: "0/0", 1: "0/1", 2: "1/1"}


def _two_pop_panel(p=1500, na=200, nb=200, n_div=400):
    """Synthetic 2-population genotype matrix (variants x samples) + labels."""
    freqA = RNG.uniform(0.05, 0.5, p)
    freqB = freqA.copy()
    div = RNG.choice(p, n_div, replace=False)
    freqB[div] = RNG.uniform(0.05, 0.5, n_div)

    def draw(freq, m):
        return RNG.binomial(2, freq[:, None] * np.ones((1, m))).astype(np.int8)

    X = np.hstack([draw(freqA, na), draw(freqB, nb)])
    return X, freqA, freqB


def _genotypes_lf(dosage: np.ndarray, p: int) -> pl.LazyFrame:
    return pl.DataFrame({
        "chrom": ["1"] * p,
        "pos": list(range(1, p + 1)),
        "ref": ["A"] * p,
        "alt": ["G"] * p,
        "GT": [_GT[int(d)] for d in dosage],
    }).lazy()


def _build_synthetic_model(model_dir: Path, panel="1000g", build="GRCh38"):
    from just_prs.ancestry_adapter import build_pca_panel

    p, na, nb = 1500, 250, 250
    X, freqA, freqB = _two_pop_panel(p=p, na=na, nb=nb)
    sites = pl.DataFrame({"chrom": ["1"] * p, "pos": list(range(1, p + 1)),
                          "ref": ["A"] * p, "alt": ["G"] * p})
    labels = pl.DataFrame({
        "iid": [f"s{i}" for i in range(na + nb)],
        "superpop": ["EUR"] * na + ["EAS"] * nb,
        "population": ["x"] * (na + nb),
    })
    info = build_pca_panel(X, sites, labels, panel=panel, assembly=build, panel_dir=model_dir)
    return info, freqB, p


def test_variant_only_vcf_imputes_homref_absent(tmp_path):
    """A variant-only VCF (hom-ref sites omitted) must still classify correctly.

    Regression: treating absent common sites as missing→mean shrinks the projection
    toward the centroid and collapses every sparse WGS sample onto the central (AMR)
    cluster. Absent sites must be imputed hom-ref (ALT dosage 0).
    """
    from just_prs.ancestry_adapter import infer_ancestry

    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    # variant-only: keep only sites where the sample carries an ALT (dosage > 0)
    full = _genotypes_lf(eas, p).collect()
    variant_only = full.filter(pl.col("GT") != "0/0").lazy()

    res = infer_ancestry(md, variant_only, panel="1000g", build="GRCh38")
    assert res.superpopulation == "EAS"
    assert res.coverage > 0.9  # absent hom-ref sites recovered

    # With array semantics (absent = untyped), coverage drops to the observed fraction.
    res_array = infer_ancestry(md, variant_only, panel="1000g", build="GRCh38",
                               assume_homref_absent=False)
    assert res_array.coverage < res.coverage


def test_infer_ancestry_consensus(tmp_path):
    """Overlapping panels contribute their readings to a single mean."""
    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md, panel="1000g")
    _build_synthetic_model(md, panel="hgdp_1kg")  # second panel, same EUR/EAS structure
    meta = tmp_path / "metadata"
    meta.mkdir(parents=True)
    for f in ("scores.parquet", "performance.parquet", "best_performance.parquet"):
        pl.DataFrame({"pgs_id": ["PGS000001"]}).write_parquet(meta / f)
    cat = PRSCatalog(cache_dir=tmp_path)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    con = cat.infer_ancestry_consensus(genotypes_lf=_genotypes_lf(eas, p),
                                       panels=("1000g", "hgdp_1kg"))
    assert con.consensus_superpopulation == "EAS"
    assert sum(con.posterior.values()) == pytest.approx(1.0, abs=0.01)
    assert len(con.per_panel) == 2
    assert len(con.methods) == 4  # 2 panels x (knn + mixture)
    for group, support in con.posterior.items():
        mean = sum(method["distribution"][group] for method in con.methods) / len(con.methods)
        assert support == pytest.approx(mean, abs=0.0001)


def test_infer_sample_ancestry_summary(tmp_path):
    """Compact SampleAncestry: consensus super-pop + a separate fine-population call."""
    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md, panel="1000g")
    _build_synthetic_model(md, panel="hgdp_1kg")
    meta = tmp_path / "metadata"
    meta.mkdir(parents=True)
    for f in ("scores.parquet", "performance.parquet", "best_performance.parquet"):
        pl.DataFrame({"pgs_id": ["PGS000001"]}).write_parquet(meta / f)
    cat = PRSCatalog(cache_dir=tmp_path)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()

    sa = cat.infer_sample_ancestry(genotypes_lf=_genotypes_lf(eas, p),
                                   panels=("1000g", "hgdp_1kg"))
    assert sa is not None
    # Super-pop comes from the canonical-5 consensus (never poisoned by fine labels).
    assert sa.superpopulation == "EAS"
    assert sa.confidence > 0.5
    assert sa.mixture_method == "consensus"
    assert sum(sa.mixture.values()) == pytest.approx(1.0, abs=0.01)
    assert sa.n_methods == 4 and len(sa.panels) == 2
    # Fine call resolved from the finest panel (HGDP here; population label "x").
    assert sa.fine_population == "x"
    assert sa.fine_panel == "hgdp_1kg"


def test_coverage_floor_returns_unknown(tmp_path):
    from just_prs.ancestry_adapter import infer_ancestry

    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    sparse = _genotypes_lf(eas, p).collect().sample(fraction=0.1, seed=3).lazy()
    # array semantics (absent = untyped, not hom-ref) so sparse input is genuinely low-coverage
    res = infer_ancestry(md, sparse, panel="1000g", build="GRCh38", coverage_floor=0.2,
                         assume_homref_absent=False)
    assert res.superpopulation == "UNKNOWN"
    assert res.coverage < 0.2


def test_allele_swap_is_matched(tmp_path):
    """A sample with ref/alt swapped relative to the model still scores (orientation-aware)."""
    from just_prs.ancestry_adapter import infer_ancestry

    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    # swap ref<->alt and invert dosage accordingly
    swapped = pl.DataFrame({
        "chrom": ["1"] * p, "pos": list(range(1, p + 1)),
        "ref": ["G"] * p, "alt": ["A"] * p,
        "GT": [_GT[int(2 - d)] for d in eas],
    }).lazy()
    res = infer_ancestry(md, swapped, panel="1000g", build="GRCh38")
    assert res.coverage == pytest.approx(1.0)
    assert res.superpopulation == "EAS"


def test_broad_to_superpop_mapping():
    assert _broad_to_superpop("European") == "EUR"
    assert _broad_to_superpop("East Asian") == "EAS"
    assert _broad_to_superpop("Hispanic or Latin American") == "AMR"
    assert _broad_to_superpop("European, East Asian") is None  # admixed -> ambiguous
    assert _broad_to_superpop(None) is None
    assert _broad_to_superpop("Greys from Zeta Reticuli") is None


def _catalog_with_dev(tmp_path: Path, dev_broad: str, dist: dict) -> PRSCatalog:
    meta = tmp_path / "metadata"
    meta.mkdir(parents=True)
    pl.DataFrame({"pgs_id": ["PGS000001"], "genome_build": ["GRCh37"],
                  "trait_reported": ["t2d"]}).write_parquet(meta / "scores.parquet")
    for f in ("performance.parquet", "best_performance.parquet"):
        pl.DataFrame({"pgs_id": ["PGS000001"]}).write_parquet(meta / f)
    pl.DataFrame({
        "pgs_id": ["PGS000001"], "dev_ancestry_broad": [dev_broad],
        "dev_ancestry_distribution": [json.dumps(dist)], "dev_is_multi_ancestry": [len(dist) > 1],
        "dev_ancestries": [list(dist)], "dev_sample_size": [1000],
        "dev_gwas_sample_size": [1000], "dev_training_sample_size": [0],
        "dev_n_ancestries": [len(dist)], "gwas_ancestry_broad": [dev_broad],
        "training_ancestry_broad": [None],
    }).write_parquet(meta / "score_development_ancestry.parquet")
    # Keep the optional publication lookup local, too.
    pl.DataFrame(schema={"pgp_id": pl.String}).write_parquet(meta / "publications.parquet")
    # Local distributions so reference_data_status reads locally (no HF pull).
    pctl = tmp_path / "percentiles"
    pctl.mkdir(parents=True)
    pl.DataFrame({
        "pgs_id": ["PGS000001"] * 2, "superpopulation": ["EUR", "EAS"],
        "mean": [0.0, 0.0], "std": [1.0, 1.0],
    }).write_parquet(pctl / "1000g_distributions.parquet")
    return PRSCatalog(cache_dir=tmp_path)


def test_coherence_dev_mismatch(tmp_path):
    cat = _catalog_with_dev(tmp_path, "East Asian", {"East Asian": 0.9, "European": 0.1})
    v = cat.assess_ancestry_coherence("PGS000001", "EUR")
    assert v.level == "dev_mismatch"
    assert v.dev_ancestry == "EAS"
    assert v.dev_sample_fraction == pytest.approx(0.1)
    assert v.reliable is False
    assert "less accurate" in v.message


def test_coherence_coherent(tmp_path):
    cat = _catalog_with_dev(tmp_path, "East Asian", {"East Asian": 0.9, "European": 0.1})
    v = cat.assess_ancestry_coherence("PGS000001", "EAS")
    assert v.level == "coherent"
    assert v.reliable is True


def test_coherence_panel_mismatch_names_no_fallback(tmp_path):
    """A population without a curve is a panel mismatch, and no other panel is named as used."""
    cat = _catalog_with_dev(tmp_path, "South Asian", {"South Asian": 1.0})
    v = cat.assess_ancestry_coherence("PGS000001", "SAS")
    assert v.level == "panel_mismatch"
    assert v.panel_ancestry is None
    assert "do not include" in v.message


def test_coherence_unknown_sample(tmp_path):
    cat = _catalog_with_dev(tmp_path, "European", {"European": 1.0})
    v = cat.assess_ancestry_coherence("PGS000001", None)
    assert v.level == "unknown"
    assert v.reliable is True


def test_prscatalog_infer_defaults_grch38(tmp_path):
    """PRSCatalog.infer_ancestry defaults the build to GRCh38 and loads the local model."""
    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md, build="GRCh38")
    # minimal cleaned metadata so PRSCatalog constructs without FTP
    meta = tmp_path / "metadata"
    meta.mkdir(parents=True)
    for f in ("scores.parquet", "performance.parquet", "best_performance.parquet"):
        pl.DataFrame({"pgs_id": ["PGS000001"]}).write_parquet(meta / f)
    cat = PRSCatalog(cache_dir=tmp_path)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    res = cat.infer_ancestry(genotypes_lf=_genotypes_lf(eas, p), panel="1000g")
    assert res.genome_build == "GRCh38"
    assert res.superpopulation == "EAS"


def test_population_resolution(tmp_path):
    """resolution='population' classifies fine pops + keeps the broad super-pop rollup."""
    from just_prs.ancestry_adapter import build_pca_panel, infer_ancestry

    md = tmp_path / "ancestry"
    p, na, nb = 1200, 200, 200
    X, freqA, freqB = _two_pop_panel(p=p, na=na, nb=nb)
    sites = pl.DataFrame({"chrom": ["1"] * p, "pos": list(range(1, p + 1)),
                          "ref": ["A"] * p, "alt": ["G"] * p})
    # distinct populations nested under super-pops
    labels = pl.DataFrame({
        "iid": [f"s{i}" for i in range(na + nb)],
        "superpop": ["EUR"] * na + ["EAS"] * nb,
        "population": ["French"] * na + ["Japanese"] * nb,
    })
    build_pca_panel(X, sites, labels, panel="hgdp_1kg", assembly="GRCh38", panel_dir=md)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    gt = _genotypes_lf(eas, p)

    fine = infer_ancestry(md, gt, panel="hgdp_1kg", build="GRCh38", resolution="population")
    assert fine.fine_population == "Japanese"      # fine call
    assert fine.superpopulation == "EAS"           # broad rollup kept for coherence/consumers
    assert "Japanese" in fine.probabilities

    # default resolution unchanged: super-pop label, no fine call
    broad = infer_ancestry(md, gt, panel="hgdp_1kg", build="GRCh38", resolution="superpop")
    assert broad.superpopulation == "EAS" and broad.fine_population is None


def test_aadr_panel_lifts_to_grch37():
    """PRSCatalog routes the aadr_ho panel to its GRCh37 model build (not GRCh38)."""
    from just_prs.prs_catalog import _ANCESTRY_PANEL_BUILD
    assert _ANCESTRY_PANEL_BUILD.get("aadr_ho") == "GRCh37"
    assert _ANCESTRY_PANEL_BUILD.get("1000g", "GRCh38") == "GRCh38"


def test_compact_wgs_keeps_absent_reference_sites(tmp_path: Path) -> None:
    _, freq, p = _build_synthetic_model(tmp_path / "ancestry")
    gt = _genotypes_lf(RNG.binomial(2, freq), p).filter(pl.col("GT") != "0/0")
    compact = gt.with_columns(
        rsid=pl.lit(""),
        genotype=pl.when(pl.col("GT") == "1/1").then(pl.lit(["G", "G"])).otherwise(pl.lit(["A", "G"])),
    )
    answer = PRSCatalog(cache_dir=tmp_path).infer_ancestry(genotypes_lf=compact)
    assert answer.coverage == 1.0


@pytest.mark.parametrize(("group", "population"), [("CSA", "Pathan"), ("MID", "Druze")])
def test_panel_native_superpopulation(tmp_path: Path, group: str, population: str) -> None:
    from just_prs.ancestry_adapter import build_pca_panel

    p, n = 1500, 200
    X, _, freq = _two_pop_panel(p=p, na=n, nb=n)
    sites = pl.DataFrame({"chrom": ["1"] * p, "pos": list(range(1, p + 1)),
                          "ref": ["A"] * p, "alt": ["G"] * p})
    labels = pl.DataFrame({"iid": [f"s{i}" for i in range(2 * n)],
                           "superpop": ["EUR"] * n + [group] * n,
                           "population": ["French"] * n + [population] * n})
    build_pca_panel(X, sites, labels, panel="hgdp_1kg", assembly="GRCh38", panel_dir=tmp_path / "ancestry")
    sample = _genotypes_lf(RNG.binomial(2, freq), p)
    cat = PRSCatalog(cache_dir=tmp_path)
    fine = cat.infer_ancestry(genotypes_lf=sample, panel="hgdp_1kg", resolution="population")
    assert fine.fine_population == population
    assert fine.superpopulation == group
    pooled = cat.infer_ancestry_consensus(genotypes_lf=sample, panels=("hgdp_1kg",), resolution="population")
    assert pooled.per_panel["hgdp_1kg"].superpopulation == group


def test_discordant_wgs_alleles_do_not_inflate_panel_coverage(tmp_path: Path) -> None:
    from just_prs.ancestry_adapter import infer_ancestry

    _, _, n = _build_synthetic_model(tmp_path)
    # Both calls spell A/A, but neither record describes the panel's A/G site.
    frame = _genotypes_lf(np.zeros(n, dtype=int), n).with_columns(
        pl.when(pl.col("pos") == 1).then(pl.lit("T"))
        .when(pl.col("pos") == 2).then(pl.lit("G|T"))
        .otherwise(pl.col("alt")).alias("alt")
    )
    result = infer_ancestry(tmp_path, frame, panel="1000g", build="GRCh38")
    assert result.n_variants_used == n - 2


@pytest.mark.parametrize("share", [0.002, 0.3, 0.7])
def test_a_partial_variant_only_vcf_gets_no_population(tmp_path: Path, share: float) -> None:
    """Gaps mean reference only in a whole genome. A near-empty or cut-off file must stay UNKNOWN.

    The bug (issue #4): three variants read as a person who is reference at every other panel site,
    and were labelled American with 70% confidence. ``share`` is how much of the file survived.
    """
    from just_prs.ancestry_adapter import infer_ancestry

    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    carried = _genotypes_lf(eas, p).collect().filter(pl.col("GT") != "0/0")
    partial = carried.head(round(carried.height * share)).lazy()
    result = infer_ancestry(md, partial, panel="1000g", build="GRCh38")
    assert result.superpopulation == "UNKNOWN"
    assert result.coverage < 0.4
    assert result.confidence == 0.0
    whole = infer_ancestry(md, carried.lazy(), panel="1000g", build="GRCh38")
    assert whole.superpopulation == "EAS" and whole.coverage > 0.9


def _all_sites(frame: pl.DataFrame) -> pl.LazyFrame:
    """The frame as a gVCF's normalized rows: one ``<*>`` record, so its gaps are unknown."""
    block = pl.DataFrame({"chrom": ["2"], "pos": [1], "ref": ["A"], "alt": ["<*>"], "GT": ["0/0"]})
    return pl.concat([frame, block.cast(dict(frame.schema))]).lazy()


@pytest.mark.parametrize("written", [0.0, 0.25, 0.5])
def test_a_file_that_leaves_out_its_reference_calls_gets_no_population(tmp_path: Path, written: float) -> None:
    """Its written sites cover over half of the panel, yet they are the sites where the person differs."""
    from just_prs.ancestry_adapter import infer_ancestry

    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md)
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    everything = _genotypes_lf(eas, p).collect()
    reference = everything.filter(pl.col("GT") == "0/0")
    kept = pl.concat([
        everything.filter(pl.col("GT") != "0/0"),
        reference.sample(round(reference.height * written), seed=1),
    ])
    for resolution in ("superpop", "population"):
        result = infer_ancestry(md, _all_sites(kept), panel="1000g", build="GRCh38", resolution=resolution)
        assert (result.superpopulation, result.fine_population, result.confidence) == ("UNKNOWN", None, 0.0)
        assert result.coverage == pytest.approx(kept.height / p)
    complete = infer_ancestry(md, _all_sites(everything), panel="1000g", build="GRCh38")
    assert complete.superpopulation == "EAS" and complete.coverage == 1.0


def test_a_partial_vcf_gets_no_consensus(tmp_path: Path) -> None:
    from just_prs.ancestry_adapter import infer_panels

    md = tmp_path / "ancestry"
    _info, freqB, p = _build_synthetic_model(md, panel="1000g")
    _build_synthetic_model(md, panel="hgdp_1kg")
    eas = RNG.binomial(2, freqB[:, None]).astype(np.int8).flatten()
    few = _genotypes_lf(eas, p).collect().filter(pl.col("GT") != "0/0").head(3).lazy()
    result = infer_panels(few, "GRCh38", md, {"1000g": "GRCh38", "hgdp_1kg": "GRCh38"}, "superpop", False)
    assert result.consensus_superpopulation == "UNKNOWN"
