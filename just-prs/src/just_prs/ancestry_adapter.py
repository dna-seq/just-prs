"""Bridge normalized just-prs genotypes and results to just-vcf's ancestry API."""

from functools import cache
from pathlib import Path

import polars as pl
from eliot import start_action
from just_vcf import Loaded, ancestry
from just_vcf.ancestry import AncestryEstimate, build_pca_panel, load_pca_panel
from just_vcf.ancestry.pca import panel_paths
from just_vcf.ancestry.prive import META_FILE, REFERENCE_FILE
from just_vcf.callset import counted_classes, variant_class_counts
from just_vcf.schema import BLOCKS, CALLS, FACETS, conform, empty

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

    Normalized arrays have the compact seven-column schema. Their ref/alt
    are observed letters, so neither is a statement about the assembly.
    A normalized gVCF has lost the block intervals. Its gaps stay unknown.
    """
    from just_prs.prs import GenotypeInputMode, _infer_genotype_input_mode

    cols = set(frame.collect_schema().names())
    array = {"genotype", "rsid"} <= cols and not cols.intersection({"start", "filter", "qual"})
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


def project(loaded: Loaded, model_dir: Path, panel: str, resolution: str,
            coverage_floor: float = ancestry.DEFAULT_COVERAGE_FLOOR) -> AncestryEstimate:
    with start_action(action_type="ancestry:infer", panel=panel, resolution=resolution):
        return ancestry.infer_ancestry(
            loaded, model_dir, panel, resolution=resolution, coverage_floor=coverage_floor,
        )


def inference_result(estimate: AncestryEstimate, resolution: str) -> AncestryInference:
    label = estimate.estimate
    fine = label if resolution == "population" else None
    broad = estimate.group_to_continental.get(fine) if fine else label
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
    coverage_floor: float = ancestry.DEFAULT_COVERAGE_FLOOR,
    assume_homref_absent: bool | None = None, resolution: str = "superpop",
) -> AncestryInference:
    """Single-panel entry point retained for callers outside PRSCatalog."""
    loaded = loaded_from_genotypes(genotypes_lf, build, assume_homref_absent=assume_homref_absent)
    return inference_result(project(loaded, model_dir, panel, resolution, coverage_floor), resolution)


def combined_result(estimates: list[AncestryEstimate], resolution: str) -> AncestryConsensus:
    """Keep each reading for display. Delegate pooling of overlapping panels to just-vcf."""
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
        per_panel={e.panel: inference_result(e, resolution) for e in estimates if e.method == "pca_knn"},
    )


def prive_available(directory: Path) -> bool:
    return all((directory / name).is_file() for name in (REFERENCE_FILE, META_FILE))


def prive_estimate(loaded: Loaded, directory: Path) -> AncestryEstimate:
    return ancestry.prive_proportions(loaded, directory)


def prive_result(estimate: AncestryEstimate) -> dict[str, object]:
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
    @cache
    def sample(assembly: str) -> Loaded:
        return loaded_from_genotypes(frame_for_build(frame, build, assembly), assembly)

    estimates = [project(sample(assembly), directory, panel, resolution) for panel, assembly in panels.items()]
    if include_prive and prive_available(directory / "prive"):
        estimates.append(prive_estimate(sample(ancestry.PRIVE_ASSEMBLY), directory / "prive"))
    return combined_result(estimates, resolution)


def infer_prive(frame: pl.LazyFrame, build: str, directory: Path) -> dict[str, object]:
    assembly = ancestry.PRIVE_ASSEMBLY
    loaded = loaded_from_genotypes(frame_for_build(frame, build, assembly), assembly)
    return prive_result(prive_estimate(loaded, directory))
