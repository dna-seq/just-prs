"""Dagster asset checks for PRS pipeline data quality.

These checks run after asset materialization and validate invariants that
the pipeline code itself cannot guarantee (e.g., data consistency between
raw scores and aggregated distributions, absence of inf/nan, statistical
plausibility of distributions).

Asset checks surface in the Dagster UI alongside each asset and can be
configured as ``blocking=True`` to prevent downstream assets from executing
when data quality is compromised.
"""

import json
import math
import os

import numpy as np
import polars as pl
from dagster import AssetCheckResult, AssetCheckSeverity, asset_check

from just_prs.reference import reference_distribution_audit_issues
from prs_pipeline.resources import CacheDirResource


# ---------------------------------------------------------------------------
# reference_scores — distribution quality checks
# ---------------------------------------------------------------------------


@asset_check(
    asset="reference_scores",
    description=(
        "Verify that every PGS ID in the distributions has exactly 5 rows "
        "(one per superpopulation: AFR, AMR, EAS, EUR, SAS)."
    ),
)
def check_distributions_superpop_completeness(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    panel = os.environ.get("PRS_PIPELINE_PANEL", "1000g")
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    subdir = "test" if test_spec else None
    dist_path = _distributions_path(cache_dir_resource, panel, subdir)

    if not dist_path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "Distributions parquet not found", "path": str(dist_path)},
        )

    df = pl.read_parquet(dist_path)
    counts = df.group_by("pgs_id").agg(pl.len().alias("count"))
    non_five = counts.filter(pl.col("count") != 5)

    return AssetCheckResult(
        passed=non_five.height == 0,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_pgs_ids": int(df["pgs_id"].n_unique()),
            "n_with_incomplete_superpops": non_five.height,
            "examples": non_five.head(5).to_dicts() if non_five.height > 0 else [],
        },
    )


@asset_check(
    asset="reference_scores",
    description=(
        "Detect inf, NaN, or zero-std values in the distributions. "
        "These indicate corrupted scoring results or edge-case PGS IDs "
        "where an entire superpopulation has identical scores."
    ),
)
def check_distributions_no_inf_nan(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    panel = os.environ.get("PRS_PIPELINE_PANEL", "1000g")
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    subdir = "test" if test_spec else None
    dist_path = _distributions_path(cache_dir_resource, panel, subdir)

    if not dist_path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "Distributions parquet not found"},
        )

    df = pl.read_parquet(dist_path)
    quality_path = dist_path.with_name(f"{panel}_quality.parquet")
    quality_df = pl.read_parquet(quality_path) if quality_path.exists() else None
    issue_df = reference_distribution_audit_issues(df, quality_df)
    issue_path = dist_path.with_name(f"{panel}_distribution_quality_issues.parquet")
    issue_df.write_parquet(issue_path)

    n_inf = df.filter(
        pl.col("mean").is_infinite() | pl.col("std").is_infinite()
    ).height
    n_nan = df.filter(pl.col("mean").is_nan() | pl.col("std").is_nan()).height
    n_zero_std = issue_df.filter(pl.col("issue") == "std_zero").height

    n_problematic = n_inf + n_nan + n_zero_std
    passed = n_problematic == 0
    severity = AssetCheckSeverity.WARN if n_zero_std > 0 and n_inf + n_nan == 0 else AssetCheckSeverity.ERROR

    return AssetCheckResult(
        passed=passed,
        severity=severity if not passed else AssetCheckSeverity.WARN,
        metadata={
            "n_total_rows": df.height,
            "n_inf": n_inf,
            "n_nan": n_nan,
            "n_zero_std": n_zero_std,
            "n_problematic_total": n_problematic,
            "issue_report_path": str(issue_path),
            "quality_report_path": str(quality_path) if quality_path.exists() else "",
            "issue_examples": issue_df.head(20).to_dicts() if issue_df.height > 0 else [],
        },
    )


@asset_check(
    asset="reference_scores",
    description=(
        "Verify the quantile ordering invariant: p5 <= p25 <= median <= p75 <= p95 "
        "for all rows. Violations indicate a bug in aggregate_distributions()."
    ),
)
def check_distributions_quantile_ordering(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    panel = os.environ.get("PRS_PIPELINE_PANEL", "1000g")
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    subdir = "test" if test_spec else None
    dist_path = _distributions_path(cache_dir_resource, panel, subdir)

    if not dist_path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "Distributions parquet not found"},
        )

    df = pl.read_parquet(dist_path)
    violated = df.filter(
        (pl.col("p5") > pl.col("p25"))
        | (pl.col("p25") > pl.col("median"))
        | (pl.col("median") > pl.col("p75"))
        | (pl.col("p75") > pl.col("p95"))
    )

    return AssetCheckResult(
        passed=violated.height == 0,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_total_rows": df.height,
            "n_violations": violated.height,
            "examples": violated.select("pgs_id", "superpopulation", "p5", "p25", "median", "p75", "p95").head(5).to_dicts() if violated.height > 0 else [],
        },
    )


@asset_check(
    asset="reference_scores",
    description=(
        "Spot-check that distributions match re-aggregation from raw per-sample "
        "scores. Catches stale distributions (e.g., distributions generated from "
        "a different scoring engine version). Samples up to 20 PGS IDs."
    ),
)
def check_distributions_vs_raw_scores(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    import random

    from just_prs.reference import aggregate_distributions

    panel = os.environ.get("PRS_PIPELINE_PANEL", "1000g")
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    subdir = "test" if test_spec else None
    cache_dir = cache_dir_resource.get_path()
    dist_path = _distributions_path(cache_dir_resource, panel, subdir)
    ref_scores_dir = cache_dir / "reference_scores" / panel

    if not dist_path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "Distributions parquet not found"},
        )

    dist_df = pl.read_parquet(dist_path)
    all_ids = dist_df["pgs_id"].unique().to_list()
    available_ids = [
        pid for pid in all_ids
        if (ref_scores_dir / pid / "scores.parquet").exists()
    ]

    if not available_ids:
        return AssetCheckResult(
            passed=True,
            severity=AssetCheckSeverity.WARN,
            metadata={"warning": "No raw score files found for spot-checking"},
        )

    rng = random.Random(42)
    sample_ids = rng.sample(available_ids, min(20, len(available_ids)))

    stale_count = 0
    stale_examples: list[dict[str, object]] = []

    for pgs_id in sample_ids:
        raw = pl.read_parquet(ref_scores_dir / pgs_id / "scores.parquet")
        fresh_dist = aggregate_distributions(raw)

        for sp in ("AFR", "AMR", "EAS", "EUR", "SAS"):
            f_row = fresh_dist.filter(pl.col("superpopulation") == sp)
            s_row = dist_df.filter(
                (pl.col("pgs_id") == pgs_id) & (pl.col("superpopulation") == sp)
            )
            if f_row.height == 0 or s_row.height == 0:
                continue

            f_mean = float(f_row["mean"][0])
            s_mean = float(s_row["mean"][0])

            if not math.isfinite(f_mean) or not math.isfinite(s_mean):
                stale_count += 1
                stale_examples.append({"pgs_id": pgs_id, "sp": sp, "issue": "non-finite"})
                continue

            if abs(f_mean) > 1e-15:
                rel_err = abs(f_mean - s_mean) / abs(f_mean)
                if rel_err > 0.01:
                    stale_count += 1
                    if len(stale_examples) < 5:
                        stale_examples.append({
                            "pgs_id": pgs_id,
                            "sp": sp,
                            "stored_mean": round(s_mean, 8),
                            "fresh_mean": round(f_mean, 8),
                            "rel_err": round(rel_err, 4),
                        })

    return AssetCheckResult(
        passed=stale_count == 0,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_sampled": len(sample_ids),
            "n_stale": stale_count,
            "stale_examples": stale_examples,
        },
    )


@asset_check(
    asset="reference_scores",
    description=(
        "Verify sample sizes are within expected 1000G panel ranges "
        "(490-893 per superpopulation). Unexpected sizes indicate a "
        "panel mismatch or corrupted psam."
    ),
)
def check_distributions_sample_sizes(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    panel = os.environ.get("PRS_PIPELINE_PANEL", "1000g")
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    subdir = "test" if test_spec else None
    dist_path = _distributions_path(cache_dir_resource, panel, subdir)

    if not dist_path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "Distributions parquet not found"},
        )

    df = pl.read_parquet(dist_path)
    min_n = int(df["n"].min())
    max_n = int(df["n"].max())

    passed = min_n >= 400 and max_n <= 1000

    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "min_n": min_n,
            "max_n": max_n,
            "expected_min": 400,
            "expected_max": 1000,
        },
    )


# ---------------------------------------------------------------------------
# hf_prs_percentiles — enriched distributions checks
# ---------------------------------------------------------------------------


@asset_check(
    asset="hf_prs_percentiles",
    description=(
        "Verify the enriched distributions parquet has all expected metadata "
        "columns joined from the cleaned PGS Catalog data."
    ),
)
def check_enriched_has_metadata_columns(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    panel = os.environ.get("PRS_PIPELINE_PANEL", "1000g")
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    subdir = "test" if test_spec else None
    dist_path = _distributions_path(cache_dir_resource, panel, subdir)

    if not dist_path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "Distributions parquet not found"},
        )

    df = pl.read_parquet(dist_path, n_rows=0)
    cols = set(df.columns)

    required_stats = {"pgs_id", "superpopulation", "mean", "std", "n", "median", "p5", "p25", "p75", "p95"}
    expected_metadata = {"name", "trait_reported", "genome_build"}

    missing_stats = required_stats - cols
    missing_metadata = expected_metadata - cols

    passed = len(missing_stats) == 0 and len(missing_metadata) == 0

    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR if missing_stats else AssetCheckSeverity.WARN,
        metadata={
            "columns_found": sorted(cols),
            "missing_stats_columns": sorted(missing_stats),
            "missing_metadata_columns": sorted(missing_metadata),
        },
    )


# ---------------------------------------------------------------------------
# cleaned_pgs_metadata — metadata quality checks
# ---------------------------------------------------------------------------


@asset_check(
    asset="cleaned_pgs_metadata",
    description=(
        "Verify cleaned metadata has at least one row per PGS ID in scores.parquet, "
        "and that genome_build values are normalized (only GRCh37, GRCh38, GRCh36, NR)."
    ),
)
def check_cleaned_metadata_quality(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    cache_dir = cache_dir_resource.get_path()
    scores_path = cache_dir / "metadata" / "scores.parquet"
    best_path = cache_dir / "metadata" / "best_performance.parquet"

    if not scores_path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "scores.parquet not found"},
        )

    scores = pl.read_parquet(scores_path)
    n_scores = scores.height
    n_unique_ids = scores["pgs_id"].n_unique()

    builds = set(scores["genome_build"].unique().to_list()) if "genome_build" in scores.columns else set()
    valid_builds = {"GRCh37", "GRCh38", "GRCh36", "NR", None}
    invalid_builds = builds - valid_builds

    has_best_perf = best_path.exists()
    n_best_perf = 0
    if has_best_perf:
        best = pl.read_parquet(best_path)
        n_best_perf = best.height

    passed = n_scores > 0 and len(invalid_builds) == 0

    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_scores": n_scores,
            "n_unique_pgs_ids": n_unique_ids,
            "genome_builds": sorted(str(b) for b in builds),
            "invalid_builds": sorted(str(b) for b in invalid_builds),
            "has_best_performance": has_best_perf,
            "n_best_performance": n_best_perf,
        },
    )


# ---------------------------------------------------------------------------
# chip_coverage — consumer-chip coverage quality check
# ---------------------------------------------------------------------------


@asset_check(
    asset="chip_coverage",
    description=(
        "Verify chip coverage ratios are in [0, 1], n_typed <= n_total, every chip "
        "covers the same set of PGS IDs, and the table is non-empty."
    ),
)
def check_chip_coverage_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    cache_dir = cache_dir_resource.get_path()
    path = cache_dir / "percentiles" / "chip_coverage.parquet"
    if not path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "chip_coverage.parquet not found"},
        )

    df = pl.read_parquet(path)
    n_bad_ratio = df.filter(
        (pl.col("coverage_ratio") < 0.0) | (pl.col("coverage_ratio") > 1.0)
    ).height
    n_bad_counts = df.filter(pl.col("n_typed") > pl.col("n_total")).height

    # Every chip must cover the same set of PGS IDs.
    ids_per_chip = df.group_by("chip").agg(pl.col("pgs_id").n_unique().alias("n_ids"))
    n_id_sets = ids_per_chip["n_ids"].n_unique()
    chips_consistent = n_id_sets <= 1

    passed = (
        df.height > 0
        and n_bad_ratio == 0
        and n_bad_counts == 0
        and chips_consistent
    )
    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_rows": df.height,
            "n_chips": df["chip"].n_unique() if df.height > 0 else 0,
            "n_scores": df["pgs_id"].n_unique() if df.height > 0 else 0,
            "n_bad_ratio": n_bad_ratio,
            "n_typed_gt_total": n_bad_counts,
            "chips_cover_same_ids": chips_consistent,
            "median_coverage_ratio": round(float(df["coverage_ratio"].median()), 4) if df.height > 0 else 0.0,
        },
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _distributions_path(
    cache_dir_resource: CacheDirResource,
    panel: str,
    subdir: str | None,
) -> "Path":
    from pathlib import Path
    cache_dir = cache_dir_resource.get_path()
    percentiles_dir = cache_dir / "percentiles"
    if subdir:
        percentiles_dir = percentiles_dir / subdir
    return percentiles_dir / f"{panel}_distributions.parquet"


@asset_check(
    asset="reference_scores",
    description=(
        "Per-sex, per-X-coding curves ({panel}_distributions_by_sex.parquet): every PGS ID of the "
        "legacy distributions has them; each (superpopulation, coding) has an all curve, and a male "
        "and a female curve either both or neither, whose sample counts add up; finite mean/std."
    ),
)
def check_distributions_by_sex_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    panel = os.environ.get("PRS_PIPELINE_PANEL", "1000g")
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    subdir = "test" if test_spec else None
    dist_path = _distributions_path(cache_dir_resource, panel, subdir)
    by_sex_path = dist_path.with_name(f"{panel}_distributions_by_sex.parquet")
    if not by_sex_path.exists() or not dist_path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "distributions or per-sex distributions missing", "path": str(by_sex_path)},
        )

    by_sex = pl.read_parquet(by_sex_path)
    legacy_ids = set(pl.read_parquet(dist_path)["pgs_id"].unique().to_list())
    missing_ids = sorted(legacy_ids - set(by_sex["pgs_id"].unique().to_list()))
    n = by_sex.pivot(on="sex", index=["pgs_id", "superpopulation", "x_coding"], values="n")
    for sex in ("all", "male", "female"):
        if sex not in n.columns:
            n = n.with_columns(pl.lit(None, dtype=pl.UInt32).alias(sex))
    incomplete = n.filter(pl.col("all").is_null() | (pl.col("male").is_null() != pl.col("female").is_null()))
    # 1000G has no sample of unknown sex, so all = male + female; allow unknowns on other panels.
    bad_counts = n.filter(pl.col("all") < pl.col("male") + pl.col("female"))
    non_finite = by_sex.filter(~pl.col("mean").is_finite() | ~pl.col("std").is_finite())

    passed = not missing_ids and incomplete.height == 0 and bad_counts.height == 0 and non_finite.height == 0
    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_pgs_ids": int(by_sex["pgs_id"].n_unique()),
            "n_rows": by_sex.height,
            "n_missing_pgs_ids": len(missing_ids),
            "missing_examples": missing_ids[:5],
            "n_incomplete_sex_sets": incomplete.height,
            "n_bad_sample_counts": bad_counts.height,
            "n_non_finite": non_finite.height,
        },
    )


# ---------------------------------------------------------------------------
# Collect all checks for registration
# ---------------------------------------------------------------------------


@asset_check(asset="ld_proxy_table", description="Validate the merged LD-proxy table schema, r² range, and target uniqueness.")
def check_ld_proxy_table_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    from just_prs.ld_proxy import LD_PROXY_TABLE_COLUMNS, ld_proxy_table_path

    cache_dir = cache_dir_resource.get_path()
    panel = os.environ.get("PRS_PIPELINE_PANEL", "1000g")

    # The published artifact is one deduplicated table per panel × chip × build
    # (per-PGS parquets are only local build intermediates).
    combos = [("gsa_v3", "GRCh38")]
    total_rows = 0
    issues: list[str] = []

    for chip, build in combos:
        path = ld_proxy_table_path(cache_dir, chip, build, panel)
        if not path.exists():
            issues.append(f"Missing merged table: {path.name}")
            continue

        df = pl.read_parquet(path)
        missing_cols = set(LD_PROXY_TABLE_COLUMNS) - set(df.columns)
        if missing_cols:
            issues.append(f"{path.name}: missing columns {missing_cols}")
            continue
        if df.height == 0:
            issues.append(f"{path.name}: empty LD proxy table")
            continue

        n_bad_r2 = df.filter(
            (pl.col("r_squared") < 0.0) | (pl.col("r_squared") > 1.0)
        ).height
        if n_bad_r2 > 0:
            issues.append(f"{path.name}: {n_bad_r2} rows with r² outside [0,1]")

        n_bad_signed = df.filter(
            (pl.col("r_signed") < -1.0) | (pl.col("r_signed") > 1.0)
        ).height
        if n_bad_signed > 0:
            issues.append(f"{path.name}: {n_bad_signed} rows with r_signed outside [-1,1]")

        # Dedup invariant: one row per target position (chrom, pos).
        n_dupe_targets = df.height - df.select("target_chr", "target_pos").n_unique()
        if n_dupe_targets > 0:
            issues.append(f"{path.name}: {n_dupe_targets} duplicate (target_chr, target_pos) rows")

        total_rows += df.height

    passed = len(issues) == 0 and total_rows > 0
    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "total_rows": total_rows,
            "n_tables_expected": len(combos),
            "issues": str(issues) if issues else "none",
        },
    )


@asset_check(
    asset="strand_flips",
    blocking=True,
    description=(
        "Validate the strand-flip table (#16) before it is published: one row per "
        "(pgs_id, chrom, pos, effect_allele, other_allele) key, null-safe; every allele a "
        "single A/C/G/T; the flipped alleles are the complements; no palindromic pair "
        "(an other_allele that is the effect allele's complement) is flipped."
    ),
)
def check_strand_flips_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    from just_prs.hf import strand_flips_filename
    from just_prs.strand import STRAND_FLIP_COLUMNS, STRAND_FLIP_KEY, complement_expr

    build = os.environ.get("PRS_PIPELINE_GENOME_BUILD", "GRCh38").strip() or "GRCh38"
    path = cache_dir_resource.get_path() / "percentiles" / strand_flips_filename(build)
    if not path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": f"missing {path}"},
        )
    df = pl.read_parquet(path)
    issues: list[str] = []
    if tuple(df.columns) != STRAND_FLIP_COLUMNS:
        issues.append(f"columns {df.columns} != {list(STRAND_FLIP_COLUMNS)}")
    else:
        n_dupes = df.height - df.select(STRAND_FLIP_KEY).unique().height  # unique() treats nulls as equal
        if n_dupes:
            issues.append(f"{n_dupes} duplicate keys")
        bases = ["A", "C", "G", "T"]
        n_bad_effect = df.filter(
            ~pl.col("effect_allele").is_in(bases) | ~pl.col("flipped_effect_allele").is_in(bases)
        ).height
        if n_bad_effect:
            issues.append(f"{n_bad_effect} rows with an effect allele that is not one A/C/G/T base")
        n_bad_other = df.filter(
            pl.col("other_allele").is_not_null() & ~pl.col("other_allele").is_in(bases)
        ).height
        if n_bad_other:
            issues.append(f"{n_bad_other} rows with a multi-base or non-ACGT other_allele")
        n_not_complement = df.filter(
            (pl.col("flipped_effect_allele") != complement_expr("effect_allele"))
            | (pl.col("other_allele").is_null() != pl.col("flipped_other_allele").is_null())
            | (pl.col("flipped_other_allele") != complement_expr("other_allele")).fill_null(False)
        ).height
        if n_not_complement:
            issues.append(f"{n_not_complement} rows whose flipped alleles are not the complements")
        n_palindromic = df.filter(
            (pl.col("other_allele") == complement_expr("effect_allele")).fill_null(False)
        ).height
        if n_palindromic:
            issues.append(f"{n_palindromic} palindromic (A/T or C/G) rows flipped")
    return AssetCheckResult(
        passed=not issues,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "genome_build": build,
            "n_rows": df.height,
            "n_scores": df["pgs_id"].n_unique() if df.height else 0,
            "issues": str(issues) if issues else "none",
        },
    )


@asset_check(
    asset="panel_rows",
    blocking=True,
    description=(
        "Validate the per-row panel table (#24) before it is published: its columns, one row per key "
        "(null-safe), a REF exactly on the rows the panel matched, and rows of both kinds."
    ),
)
def check_panel_rows_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    from just_prs.panel_rows import PANEL_ROW_COLUMNS, PANEL_ROW_KEY, panel_rows_filename

    build = os.environ.get("PRS_PIPELINE_GENOME_BUILD", "GRCh38").strip() or "GRCh38"
    path = cache_dir_resource.get_path() / "percentiles" / panel_rows_filename(build)
    if not path.exists():
        return AssetCheckResult(passed=False, severity=AssetCheckSeverity.ERROR, metadata={"error": f"missing {path}"})
    df = pl.read_parquet(path)
    issues: list[str] = []
    if tuple(df.columns) != PANEL_ROW_COLUMNS:
        issues.append(f"columns {df.columns} != {list(PANEL_ROW_COLUMNS)}")
    else:
        if n_dupes := df.height - df.select(PANEL_ROW_KEY).unique().height:
            issues.append(f"{n_dupes} duplicate keys")
        if n_bad := df.filter(pl.col("ref").is_not_null() != pl.col("matched")).height:
            issues.append(f"{n_bad} rows whose REF and match disagree")
        if not df["matched"].any() or df["matched"].all():
            issues.append("rows of only one kind")
        named_only_ref = pl.col("matched") & ~pl.col("has_other") & (pl.col("effect_allele") == pl.col("ref"))
        if n_kind := df.filter(pl.col("counted_snv").is_not_null() != named_only_ref).height:
            issues.append(f"{n_kind} rows whose record kind is given or missing against the rule")
    return AssetCheckResult(
        passed=not issues, severity=AssetCheckSeverity.ERROR,
        metadata={"genome_build": build, "n_rows": df.height, "issues": str(issues) if issues else "none"},
    )


@asset_check(
    asset="reference_allele_universe",
    description=(
        "Validate the reference-allele universe: resolved REF bases are clean "
        "(single A/C/G/T for the FASTA tier; non-empty for panel), ref_source is "
        "one of {panel, fasta, unresolved}, unresolved rows carry a null ref, and "
        "the table is non-empty."
    ),
)
def check_reference_allele_universe_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    cache_dir = cache_dir_resource.get_path()
    path = cache_dir / "percentiles" / "reference_allele_universe.parquet"
    if not path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": f"missing {path}"},
        )

    df = pl.read_parquet(path)
    issues: list[str] = []

    valid_sources = {"panel", "fasta", "unresolved"}
    bad_sources = set(df["ref_source"].unique().to_list()) - valid_sources
    if bad_sources:
        issues.append(f"unexpected ref_source values: {bad_sources}")

    # Resolved rows must have a non-null REF; unresolved must be null.
    n_resolved_null = df.filter(
        (pl.col("ref_source") != "unresolved") & pl.col("ref").is_null()
    ).height
    if n_resolved_null:
        issues.append(f"{n_resolved_null} resolved rows with null ref")
    n_unresolved_nonnull = df.filter(
        (pl.col("ref_source") == "unresolved") & pl.col("ref").is_not_null()
    ).height
    if n_unresolved_nonnull:
        issues.append(f"{n_unresolved_nonnull} unresolved rows with non-null ref")

    # FASTA tier must be a single A/C/G/T base.
    n_bad_fasta = df.filter(
        (pl.col("ref_source") == "fasta")
        & ~pl.col("ref").is_in(["A", "C", "G", "T"])
    ).height
    if n_bad_fasta:
        issues.append(f"{n_bad_fasta} fasta rows with non-ACGT/multi-base ref")

    # Unique positions (no duplicate (chrom,pos)).
    n_dupes = df.height - df.select("chrom", "pos").n_unique()
    if n_dupes:
        issues.append(f"{n_dupes} duplicate (chrom,pos) rows")

    passed = len(issues) == 0 and df.height > 0
    n_unresolved = df.filter(pl.col("ref_source") == "unresolved").height
    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_positions": df.height,
            "n_panel": df.filter(pl.col("ref_source") == "panel").height,
            "n_fasta": df.filter(pl.col("ref_source") == "fasta").height,
            "n_unresolved": n_unresolved,
            "issues": str(issues) if issues else "none",
        },
    )


# ---------------------------------------------------------------------------
# cleaned_pgs_metadata — development-ancestry quality check (F19/F21)
# ---------------------------------------------------------------------------


@asset_check(
    asset="cleaned_pgs_metadata",
    description=(
        "Verify score_development_ancestry.parquet: one row per PGS ID (no duplicates), "
        "non-empty, dev_ancestry_distribution fractions sum to ~1, dev_is_multi_ancestry "
        "agrees with dev_n_ancestries, and sample sizes are non-negative."
    ),
)
def check_dev_ancestry_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    cache_dir = cache_dir_resource.get_path()
    path = cache_dir / "metadata" / "score_development_ancestry.parquet"
    if not path.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "score_development_ancestry.parquet not found"},
        )

    df = pl.read_parquet(path)
    n_rows = df.height
    n_unique = df["pgs_id"].n_unique() if "pgs_id" in df.columns else 0
    has_dupes = n_rows != n_unique

    # distribution fractions sum to ~1 for every non-null row
    bad_dist = 0
    for j in df["dev_ancestry_distribution"].drop_nulls().to_list():
        try:
            total = sum(json.loads(j).values())
        except (ValueError, TypeError):
            bad_dist += 1
            continue
        if not math.isclose(total, 1.0, abs_tol=0.01):
            bad_dist += 1

    # multi-ancestry flag must agree with the distinct-ancestry count
    flag_mismatch = df.filter(
        pl.col("dev_is_multi_ancestry") != (pl.col("dev_n_ancestries") > 1)
    ).height

    neg_samples = df.filter(
        (pl.col("dev_sample_size") < 0)
        | (pl.col("dev_gwas_sample_size") < 0)
        | (pl.col("dev_training_sample_size") < 0)
    ).height

    passed = (
        n_rows > 0
        and not has_dupes
        and bad_dist == 0
        and flag_mismatch == 0
        and neg_samples == 0
    )
    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_rows": n_rows,
            "n_unique_pgs_ids": n_unique,
            "has_duplicate_pgs_ids": has_dupes,
            "n_bad_distribution_sums": bad_dist,
            "n_multi_ancestry_flag_mismatch": flag_mismatch,
            "n_negative_sample_sizes": neg_samples,
            "n_multi_ancestry": int(df["dev_is_multi_ancestry"].sum()) if n_rows else 0,
        },
    )


# ---------------------------------------------------------------------------
# ancestry_pca_model — reference-PCA model quality check
# ---------------------------------------------------------------------------


@asset_check(
    asset="ancestry_pca_model",
    description=(
        "Verify each built ancestry model: artifacts present, loadings/refpcs shapes "
        "consistent with n_pcs, every reference sample labelled, leave-one-out super-pop "
        "accuracy >= 0.90, and no NaN/inf in loadings."
    ),
)
def check_ancestry_model_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    cache_dir = cache_dir_resource.get_path()
    model_dir = cache_dir / "ancestry"
    metas = sorted(model_dir.glob("ancestry_model_*_meta.json"))
    if not metas:
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": f"no ancestry models found in {model_dir}"},
        )

    issues: list[str] = []
    accuracies: dict[str, float] = {}
    for meta_path in metas:
        meta = json.loads(meta_path.read_text())
        tag = f"{meta.get('panel')}_{meta.get('build')}"
        sites_path = model_dir / f"ancestry_model_{tag}.parquet"
        refpcs_path = model_dir / f"ancestry_refpcs_{tag}.parquet"
        if not sites_path.exists() or not refpcs_path.exists():
            issues.append(f"{tag}: missing artifact parquet")
            continue
        dim_online = int(meta.get("dim_online", 0))
        sites = pl.read_parquet(sites_path)
        u_cols = [c for c in sites.columns if c.startswith("u")]
        if len(u_cols) != dim_online:
            issues.append(f"{tag}: {len(u_cols)} loading cols != dim_online {dim_online}")
        load = sites.select(u_cols).to_numpy()
        if not np.isfinite(load).all():
            issues.append(f"{tag}: non-finite loadings")
        refpcs = pl.read_parquet(refpcs_path)
        if refpcs["superpop"].null_count() > 0:
            issues.append(f"{tag}: unlabelled reference samples")
        acc = float(meta.get("loo_accuracy", 0.0))
        accuracies[tag] = acc
        if acc < 0.90:
            issues.append(f"{tag}: LOO accuracy {acc:.3f} < 0.90")

    passed = len(issues) == 0
    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_models": len(metas),
            "loo_accuracy": str({k: round(v, 4) for k, v in accuracies.items()}),
            "issues": str(issues) if issues else "none",
        },
    )


@asset_check(
    asset="sample_score_evidence",
    blocking=True,
    description=(
        "Blocking evidence invariants: unique keys, no actionability without a "
        "cited guideline, no pharmacology without a drug-response PGS, longevity "
        "traits carry aging, no abstract without a compatible license."
    ),
)
def check_sample_score_evidence_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    from just_prs.sample_scores.evidence.checks import EvidenceCheckError, validate_evidence_tables
    from just_prs.sample_scores.evidence.contexts import drug_response_pgs_ids
    from just_prs.sample_scores.evidence.models import (
        ActionabilityRecord,
        GuidelineRecord,
        GuidelineTraitLink,
        PaperRecord,
        RecordSearchTerm,
        ScorePaperLink,
        ScoreTraitLink,
        TraitContextRecord,
        TraitRecord,
    )
    from just_prs.sample_scores.store import sample_scores_dir
    from just_prs.scoring import parquet_cache_is_readable

    output_dir = sample_scores_dir(cache_dir_resource.get_path())

    def _load[T](name: str, model: type[T]) -> list[T]:
        path = output_dir / f"{name}.parquet"
        if not parquet_cache_is_readable(path):
            return []
        frame = pl.read_parquet(path)
        return [model.model_validate(row) for row in frame.iter_rows(named=True)]

    traits = _load("traits", TraitRecord)
    if not traits:
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "traits.parquet missing or empty"},
        )
    score_links = _load("score_trait_links", ScoreTraitLink)
    papers = _load("papers", PaperRecord)
    paper_links = _load("score_paper_links", ScorePaperLink)
    guidelines = _load("guidelines", GuidelineRecord)
    guideline_links = _load("guideline_trait_links", GuidelineTraitLink)
    actionability = _load("actionability", ActionabilityRecord)
    contexts = _load("trait_contexts", TraitContextRecord)
    terms = _load("record_search_terms", RecordSearchTerm)
    pgs_by_trait: dict[str, set[str]] = {}
    for link in score_links:
        pgs_by_trait.setdefault(link.trait_id, set()).add(link.pgs_id)
    scores_path = cache_dir_resource.get_path() / "metadata" / "scores.parquet"
    drug_pgs: set[str] = set()
    if parquet_cache_is_readable(scores_path):
        drug_pgs = drug_response_pgs_ids(pl.read_parquet(scores_path).iter_rows(named=True))
    try:
        validate_evidence_tables(
            traits=traits,
            score_trait_links=score_links,
            papers=papers,
            score_paper_links=paper_links,
            guidelines=guidelines,
            guideline_trait_links=guideline_links,
            actionability=actionability,
            trait_contexts=contexts,
            record_search_terms=terms,
            drug_response_pgs_ids=drug_pgs,
            score_trait_pgs_by_trait=pgs_by_trait,
        )
    except EvidenceCheckError as exc:
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": str(exc)},
        )
    return AssetCheckResult(
        passed=True,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_traits": len(traits),
            "n_papers": len(papers),
            "n_guidelines": len(guidelines),
            "n_actionability": len(actionability),
        },
    )


@asset_check(
    asset="sample_score_integration",
    blocking=True,
    description=(
        "Blocking integration invariants: unique keys, eligibility matches "
        "status/quarantine/reference validity, five-pop metrics, ancestry-selected "
        "summaries match summarize_trait_rows, no private aliases."
    ),
)
def check_sample_score_integration_valid(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    from just_prs.sample_scores.integration.checks import validate_integration_outputs
    from just_prs.sample_scores.integration.staging import staged_path
    from just_prs.sample_scores.store import sample_scores_dir
    from just_prs.scoring import parquet_cache_is_readable

    cache_dir = cache_dir_resource.get_path()
    output_dir = sample_scores_dir(cache_dir)
    analysis_path = output_dir / "model_analysis.parquet"
    summaries_path = output_dir / "trait_summaries.parquet"
    runtime_path = staged_path("runtime_results.parquet", cache_dir)
    if not parquet_cache_is_readable(analysis_path) or not parquet_cache_is_readable(summaries_path):
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"error": "integration outputs missing or unreadable"},
        )
    report = validate_integration_outputs(
        cache_dir=cache_dir,
        analysis=pl.read_parquet(analysis_path),
        summaries=pl.read_parquet(summaries_path),
        runtime=pl.read_parquet(runtime_path),
        recompute_summaries=True,
    )
    return AssetCheckResult(
        passed=report.passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_analysis_rows": report.n_analysis_rows,
            "n_eligible": report.n_eligible,
            "n_summaries": report.n_summaries,
            "issues": report.issues,
        },
    )


@asset_check(
    asset="public_sample_runtime_results",
    blocking=True,
    description=(
        "Blocking runtime matrix: one ok/failed row per sample×PGS×profile, "
        "no private samples or local paths, compaction parity with checkpoint keys."
    ),
)
def check_public_sample_runtime_complete(
    cache_dir_resource: CacheDirResource,
) -> AssetCheckResult:
    from just_prs.canary_audit import parse_canary_samples_env
    from just_prs.sample_scores.completeness import validate_runtime_results
    from just_prs.sample_scores.engine import expected_checkpoint_keys

    cache_dir = cache_dir_resource.get_path()
    vcf_env = os.environ.get("PRS_CANARY_VCFS", "").strip()
    samples = parse_canary_samples_env(vcf_env, cache_dir) if vcf_env else []
    pgs_ids_raw = os.environ.get("PRS_CANARY_PGS_IDS", "").strip()
    requested = [part.strip() for part in pgs_ids_raw.split(",") if part.strip()] or None
    limit_raw = os.environ.get("PRS_CANARY_LIMIT", "").strip()
    limit = int(limit_raw) if limit_raw else None
    expected_keys = None
    if samples:
        expected_keys = expected_checkpoint_keys(
            samples, cache_dir, pgs_ids=requested, limit=limit
        )
    from just_prs.sample_scores.engine import current_scoring_fingerprints

    report = validate_runtime_results(
        cache_dir,
        expected_checkpoint_keys=expected_keys,
        current_scoring_fingerprints=current_scoring_fingerprints(cache_dir),
        require_ancestry=True,
    )
    return AssetCheckResult(
        passed=report.passed,
        severity=AssetCheckSeverity.ERROR,
        metadata={
            "n_rows": report.n_rows,
            "n_ok": report.n_ok,
            "n_failed": report.n_failed,
            "n_expected": report.n_expected,
            "issues": report.issues,
        },
    )


ALL_ASSET_CHECKS = [
    check_distributions_superpop_completeness,
    check_distributions_no_inf_nan,
    check_distributions_quantile_ordering,
    check_distributions_vs_raw_scores,
    check_distributions_sample_sizes,
    check_distributions_by_sex_valid,
    check_enriched_has_metadata_columns,
    check_cleaned_metadata_quality,
    check_dev_ancestry_valid,
    check_ancestry_model_valid,
    check_chip_coverage_valid,
    check_ld_proxy_table_valid,
    check_reference_allele_universe_valid,
    check_strand_flips_valid,
    check_panel_rows_valid,
    check_sample_score_evidence_valid,
    check_public_sample_runtime_complete,
    check_sample_score_integration_valid,
]
