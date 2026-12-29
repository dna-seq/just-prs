"""Bridge normalized just-prs genotypes and results to just-vcf's ancestry API."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from eliot import start_action

if TYPE_CHECKING:
    from just_vcf import Loaded
    from just_vcf.ancestry import AncestryEstimate, build_pca_panel, load_pca_panel

from just_prs.models import AncestryConsensus, AncestryInference
from just_prs.vcf import (
    BLOCKS_MARKER,
    detect_genome_build,
    gt_allele_indices,
    gt_is_haploid_expr,
    gt_no_call_expr,
    read_genotypes,
    record_alleles_expr,
)

__all__ = [
    "ancestry_input", "build_pca_panel", "combined_result", "infer_ancestry", "inference_result",
    "infer_panels", "infer_prive", "frame_for_build", "load_pca_panel", "loaded_from_genotypes", "panel_paths", "project", "prive_available",
    "prive_estimate", "prive_result",
]


def __getattr__(name: str):
    """Resolve panel builders only on demand, after the UI server fork."""
    if name in {"build_pca_panel", "load_pca_panel"}:
        from just_vcf import ancestry

        return getattr(ancestry, name)
    raise AttributeError(name)


def panel_paths(panel_dir: Path, panel: str, assembly: str) -> dict[str, Path]:
    from just_vcf.ancestry.pca import panel_paths as paths

    return paths(panel_dir, panel, assembly)


def ancestry_input(
    path: Path | str | None, frame: pl.LazyFrame | None, build: str | None,
) -> tuple[pl.LazyFrame, str]:
    if frame is None:
        if path is None:
            raise ValueError("provide genotypes_path or genotypes_lf")
        frame = read_genotypes(path)
        build = build or detect_genome_build(path)
    return frame, build or "GRCh38"


def _alleles(frame: pl.LazyFrame) -> pl.Expr:
    if "genotype" in frame.collect_schema():
        return pl.col("genotype")
    # Public API callers can still supply just chrom, pos, ref, alt and GT.
    first, second = gt_allele_indices()
    indices = pl.when(gt_is_haploid_expr()).then(pl.concat_list(first)).otherwise(pl.concat_list(first, second))
    return record_alleles_expr().list.gather(indices, null_on_oob=True)


def loaded_from_genotypes(
    frame: pl.LazyFrame, build: str, *, assume_homref_absent: bool | None = None,
) -> Loaded:
    """Build one in-memory facet. Only discovery calls can imply weak reference.

    On an array the two observed letters are stored as ref/alt, so a
    homozygote has identical ref and alt. WGS inputs may be just as narrow.
    Gaps between explicit gVCF observations stay unknown.
    """
    from just_vcf import Loaded
    from just_vcf.callset import counted_classes, variant_class_counts
    from just_vcf.schema import BLOCKS, CALLS, FACETS, conform, empty

    from just_prs.prs import GenotypeInputMode, _infer_genotype_input_mode

    cols = set(frame.collect_schema().names())
    array = frame.select(
        ((pl.col("ref") == pl.col("alt")) & pl.col("GT").is_in(["1/1", "1|1", "1"])).any()
    ).collect().item()
    if assume_homref_absent is None:
        assume_homref_absent = not array and _infer_genotype_input_mode(frame) == GenotypeInputMode.VARIANT_ONLY
    weak = assume_homref_absent and not array and BLOCKS_MARKER not in cols
    # Local join key, scoped to this single Loaded. No source digest is known.
    key = "just_prs"
    calls = frame.select(
        pl.lit(key).alias("facet_id"),
        pl.col("chrom").cast(pl.String).str.replace("(?i)^chr", "").replace({"M": "MT"}),
        "pos",
        (pl.col("end") if "end" in cols else pl.col("pos")).alias("end_pos"),
        pl.lit("not_run").alias("ref_check"),
        pl.when(gt_no_call_expr()).then(None).otherwise(_alleles(frame)).alias("gt_alleles"),
        *([] if array else [
            pl.col("GT").alias("source_gt"),
            pl.col("ref").alias("source_ref"),
            pl.col("alt").str.replace_all(",", "|", literal=True).str.split("|").alias("alts"),
        ]),
    )
    # just-vcf requires actual SNV evidence to count a missing panel SNV as reference.
    classes = None if array else counted_classes(variant_class_counts(calls))
    facets = pl.LazyFrame({
        "facet_id": [key], "assembly_label": [build], "assembly_label_basis": ["stated"],
        "family": ["genotype_table" if array else "variant_calls"],
        "callset_type": ["array" if array else "wgs" if weak else None],
        "absence_means": ["weak_reference" if weak else "unknown"],
        "variant_classes": [classes],
    })
    return Loaded(facets=conform(facets, FACETS), calls=conform(calls, CALLS), blocks=empty(BLOCKS))


# A site missing from a variant-only file means reference only if the file covers the genome.
# Everyone carries a non-reference allele at about half of a panel's sites: 50 to 57 % in each
# of the 3,202 people of 1000G, on both published panels (measured 2026-12-16). Fewer records
# than this is a cut-off, near-empty or targeted file, whose gaps say nothing.
MIN_WHOLE_GENOME_SITE_SHARE = 0.4


def _panel_input(loaded: Loaded, model_dir: Path, panel: str) -> Loaded:
    """Keep incompatible WGS records present as unknowns, even for a matching hom-ref GT.

    just-vcf reads the observed letters. For a sequence call we also require
    the full biallelic record to describe the panel site in either orientation.
    Arrays supply only observed letters and have no such record.
    """
    assembly, family = loaded.facets.select("assembly_label", "family").collect().row(0)
    sites_path = panel_paths(model_dir, panel, assembly)["sites"]
    if family == "genotype_table" or not sites_path.exists():
        return loaded
    sites = pl.scan_parquet(sites_path).select(
        "chrom", pl.col("pos").cast(pl.UInt32),
        pl.col("ref").alias("_ref"), pl.col("effect_allele").alias("_alt"),
    )
    ref, alt = pl.col("source_ref"), pl.col("alts").list.first()
    compatible = (pl.col("alts").list.len() == 1) & (
        ((ref == pl.col("_ref")) & (alt == pl.col("_alt")))
        | ((ref == pl.col("_alt")) & (alt == pl.col("_ref")))
    )
    calls = (
        loaded.calls.join(sites, on=["chrom", "pos"], how="inner")
        .with_columns(pl.when(compatible).then(pl.col("gt_alleles")).alias("gt_alleles"))
        .drop("_ref", "_alt")
    )
    return loaded.model_copy(update={"calls": calls})


# A file whose gaps are unknown is read at its written sites alone, which is a fair sample of the
# genome only if it writes its reference calls too. In a complete genome 43 to 50 % of the panel's
# called sites are homozygous reference (each of the 3,202 people of 1000G, 1000g panel, 2026-12-29).
# A smaller share means the file wrote the sites where this person differs and dropped the rest, as a
# gVCF with <*> on only some records does, and just-vcf 0.2 then names a group from the difference alone.
MIN_REFERENCE_CALL_SHARE = 0.4


def _refusal(sample: Loaded, n_sites: int, check_absence: bool) -> tuple[str, float] | None:
    """Why the file's records at the panel's sites are no fair sample of the genome, with the share."""
    family, absence = sample.facets.select("family", "absence_means").collect().row(0)
    if family == "genotype_table":
        return None
    if absence == "weak_reference":
        share = sample.calls.select(pl.struct("chrom", "pos").n_unique()).collect().item() / n_sites
        return ("not_a_whole_genome", share) if check_absence and share < MIN_WHOLE_GENOME_SITE_SHARE else None
    letters = pl.col("gt_alleles")
    called = sample.calls.filter(letters.list.len() > 0, ~letters.list.eval(pl.element().is_null()).list.any())
    reference = (letters.list.n_unique() == 1) & (letters.list.first() == pl.col("source_ref"))
    n_called, n_reference = called.select(pl.len(), reference.sum()).collect().row(0)
    if n_called == 0 or n_reference / n_called >= MIN_REFERENCE_CALL_SHARE:
        return None
    return "reference_calls_missing", n_reference / n_called


def project(loaded: Loaded, model_dir: Path, panel: str, resolution: str,
            coverage_floor: float | None = None, *, check_absence: bool = True) -> AncestryEstimate:
    """One panel's estimate. ``check_absence=False`` takes the caller's word that gaps mean reference."""
    from just_vcf import ancestry

    if coverage_floor is None:
        coverage_floor = ancestry.DEFAULT_COVERAGE_FLOOR
    with start_action(action_type="ancestry:infer", panel=panel, resolution=resolution) as action:
        sample = _panel_input(loaded, model_dir, panel)
        assembly = sample.facets.select("assembly_label").collect().item()
        sites_path = panel_paths(model_dir, panel, assembly)["sites"]
        if sites_path.exists():
            n_sites = pl.scan_parquet(sites_path).select(pl.len()).collect().item()
            refusal = _refusal(sample, n_sites, check_absence)
            if refusal is not None:
                reason, share = refusal
                action.log(message_type=f"ancestry:{reason}", site_share=round(share, 4))
                # Gaps count as unknown, so the reported coverage is what the file wrote, and no
                # coverage is enough.
                sample = sample.model_copy(update={
                    "facets": sample.facets.with_columns(pl.lit("unknown").alias("absence_means")),
                })
                coverage_floor = float("inf")
        # The jackknife's error bars reach no result of ours and took 5 of a call's 7 seconds.
        return ancestry.infer_ancestry(
            sample, model_dir, panel, resolution=resolution, coverage_floor=coverage_floor, jackknife=False,
        )


def inference_result(estimate: AncestryEstimate, resolution: str, model_dir: Path) -> AncestryInference:
    label = estimate.estimate
    fine = label if resolution == "population" else None
    broad = label
    if fine:
        # The continental rollup used for consensus remaps CSA and drops MID.
        # Recover the panel's own label from its small reference PC table.
        paths = panel_paths(model_dir, estimate.panel, estimate.panel_assembly)
        broad = (
            pl.scan_parquet(paths["refpcs"])
            .filter(pl.col("population") == fine)
            .select(pl.col("superpop").first())
            .collect().item()
        )
    return AncestryInference(
        panel=estimate.panel,
        genome_build=estimate.panel_assembly or estimate.facet_assembly or "unknown",
        superpopulation=broad or "UNKNOWN",
        fine_population=fine,
        confidence=estimate.probabilities.get(label, 0.0) if label else 0.0,
        probabilities=estimate.probabilities,
        pc_coords=list(estimate.pc_coords or ()),
        n_variants_used=estimate.n_sites_used or 0,
        n_variants_model=estimate.n_sites_panel or 0,
        coverage=estimate.coverage or 0.0,
        mixture=estimate.proportions,
        mixture_method=estimate.proportion_method,
    )


def infer_ancestry(
    model_dir: Path, genotypes_lf: pl.LazyFrame, *, panel: str, build: str,
    coverage_floor: float | None = None,
    assume_homref_absent: bool | None = None, resolution: str = "superpop",
) -> AncestryInference:
    """Single-panel entry point retained for callers outside PRSCatalog."""
    loaded = loaded_from_genotypes(genotypes_lf, build, assume_homref_absent=assume_homref_absent)
    estimate = project(
        loaded, model_dir, panel, resolution, coverage_floor, check_absence=assume_homref_absent is None,
    )
    return inference_result(estimate, resolution, model_dir)


def combined_result(estimates: list[AncestryEstimate], resolution: str, model_dir: Path) -> AncestryConsensus:
    """Keep each reading for display. Delegate pooling of overlapping panels to just-vcf."""
    from just_vcf import ancestry

    combined = ancestry.consensus(estimates)
    label = combined.estimate or "UNKNOWN"
    methods = []
    for witness in combined.witnesses:
        for reading in witness.readings:
            method = "knn" if reading.reading == "probabilities" else "mixture"
            methods.append({
                "panel": reading.panel, "method": "qp" if reading.method == "prive_qp" else method,
                "superpopulation": max(reading.distribution, key=reading.distribution.__getitem__),
                "distribution": reading.distribution,
            })
    return AncestryConsensus(
        consensus_superpopulation=label, posterior=combined.probabilities,
        confidence=combined.probabilities.get(label, 0.0), methods=methods,
        per_panel={e.panel: inference_result(e, resolution, model_dir) for e in estimates if e.method == "pca_knn"},
    )


def prive_available(directory: Path) -> bool:
    from just_vcf.ancestry.prive import META_FILE, REFERENCE_FILE

    return all((directory / name).is_file() for name in (REFERENCE_FILE, META_FILE))


def prive_estimate(loaded: Loaded, directory: Path) -> AncestryEstimate:
    from just_vcf import ancestry

    return ancestry.prive_proportions(loaded, directory)


def prive_result(estimate: AncestryEstimate) -> dict[str, object]:
    from just_vcf import ancestry

    proportions = estimate.proportions or {}
    return {
        "proportions": proportions,
        "continental": ancestry.to_continental(proportions, estimate.group_to_continental),
        "n_variants_used": estimate.n_sites_used or 0,
    }


def frame_for_build(frame: pl.LazyFrame, build: str, assembly: str) -> pl.LazyFrame:
    if build == assembly:
        return frame
    from just_prs.liftover import lift_frame

    lifted, _ = lift_frame(frame.collect(), build, assembly, chrom_col="chrom", pos_col="pos")
    return lifted.lazy()


def infer_panels(
    frame: pl.LazyFrame, build: str, directory: Path, panels: dict[str, str],
    resolution: str, include_prive: bool,
) -> AncestryConsensus:
    from just_vcf import ancestry

    @cache
    def sample(assembly: str) -> Loaded:
        return loaded_from_genotypes(frame_for_build(frame, build, assembly), assembly)

    estimates = [project(sample(assembly), directory, panel, resolution) for panel, assembly in panels.items()]
    # Privé's sites have no measured limits of their own: a file every panel refused is refused there too.
    if include_prive and prive_available(directory / "prive") and any(e.estimate for e in estimates):
        estimates.append(prive_estimate(sample(ancestry.PRIVE_ASSEMBLY), directory / "prive"))
    return combined_result(estimates, resolution, directory)


def infer_prive(frame: pl.LazyFrame, build: str, directory: Path) -> dict[str, object]:
    from just_vcf import ancestry

    assembly = ancestry.PRIVE_ASSEMBLY
    loaded = loaded_from_genotypes(frame_for_build(frame, build, assembly), assembly)
    return prive_result(prive_estimate(loaded, directory))
