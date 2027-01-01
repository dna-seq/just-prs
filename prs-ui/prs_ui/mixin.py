"""Reusable PRS computation mixin and helper functions.

This module contains ``PRSComputeStateMixin`` and all supporting constants
and helper functions.  It deliberately contains **no concrete rx.State
subclasses** so that consumer apps can ``from prs_ui.mixin import
PRSComputeStateMixin`` without registering demo-app states.
"""

import asyncio
import csv
import io
import json
import math
import os
import tempfile
import urllib.parse
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import polars as pl
import reflex as rx
from reflex_mui_datagrid.lazyframe_grid import (
    LazyFrameGridMixin,
    _cache_registry,
    _get_cache,
    apply_filter_model,
)

from just_prs.contributions import extract_prs_contributions
from just_prs.enrich import enrich_prs_result, refresh_row_absolute_risk
from just_prs.ftp import METADATA_FILES
from just_prs.models import AbsoluteRiskStatus, PercentileBasis
from just_prs.prs import PRSEngine, compute_prs, compute_prs_duckdb
from just_prs.prs_catalog import PRSCatalog
from just_prs.reference import SUPERPOPULATIONS
from just_prs.sample_scores import lookup_precomputed_prs
from just_prs.score_direction import (
    SCORE_DIRECTION_COLUMNS,
    axis_tone,
    curation_badge,
    curation_status,
    direction_detail,
    direction_tone,
    has_inverted_deposit,
    higher_score_means,
    legacy_percentile_tone,
)
from just_prs.scoring import resolve_cache_dir
from just_prs.trait_search import group_aliases
from just_prs.vcf import read_genotypes
from just_prs.trait_summary import (
    TraitSummaryStats,
    NO_MAPPED_H2,
    detect_trait_outliers,
    format_percentile_with_panel,
    resolve_row_percentile,
    risk_basis_label,
    summarize_heritability,
    row_risk_withheld,
    summarize_trait_rows,
    trait_overall_signal,
)
from just_prs.viz import (
    SAMPLE_COLORS,
    build_prs_ai_prompt,
    plot_prs_bell_curve,
    plot_prs_multi_ancestry,
    plot_trait_scores,
    trait_report_html,
    _std_bell_curve_data,
)

SHEET_NAMES: list[str] = list(METADATA_FILES.keys())

_REFERENCE_AUDIT_ISSUE_LABELS: dict[str, str] = {
    "quality_report_missing": "Reference quality report missing",
    "quality_match_metadata_missing": (
        "Reference match metadata missing; old reference run cannot prove variant coverage"
    ),
    "quality_low_match_rate": "Low reference-panel match rate",
    "canary_collapsed_percentile": (
        "Canary genomes collapsed to 0th/100th percentile — user score is not on the reference scale"
    ),
    "quality_sample_count_mismatch": "Reference sample count mismatch",
    "quality_score_mean_mismatch": "Reference mean is stale vs raw scores",
    "quality_score_std_mismatch": "Reference standard deviation is stale vs raw scores",
    "missing_distribution_columns": "Reference distribution schema is incomplete",
    "missing_quality_columns": "Reference quality report schema is incomplete",
}

SHEET_LABELS: dict[str, str] = {
    "scores": "Scores",
    "publications": "Publications",
    "efo_traits": "EFO Traits",
    "score_development_samples": "Dev Samples",
    "performance_metrics": "Performance",
    "evaluation_sample_sets": "Eval Samples",
    "cohorts": "Cohorts",
}

SUPERPOPULATION_LABELS: dict[str, str] = {
    "AFR": "African",
    "AMR": "American",
    "EAS": "East Asian",
    "EUR": "European",
    "SAS": "South Asian",
}

_RESULT_GRID_ROW_HEIGHT_PX = 72
_RESULT_GRID_CHROME_HEIGHT_PX = 66
_RESULT_GRID_GROUP_HEADER_HEIGHT_PX = 40
VISIBLE_RESULT_ROWS = 10
_OVERFLOW_RESULT_VISIBLE_ROWS = 10


def preview_result_rows(rows: list[dict[str, Any]], limit: int = VISIBLE_RESULT_ROWS) -> list[dict[str, Any]]:
    """First *limit* result rows shown in the open table."""
    return list(rows[:limit])


def overflow_result_rows(rows: list[dict[str, Any]], limit: int = VISIBLE_RESULT_ROWS) -> list[dict[str, Any]]:
    """Result rows hidden behind the 'show more' dropdown."""
    return list(rows[limit:])


# Rendered trait reports are rebuilt from already-computed rows. Cache them so
# switching Heart disease ↔ Intelligence does not re-run Altair + HTML each click.
_TRAIT_CHART_CACHE: dict[str, dict[str, Any]] = {}


TRAIT_GROUP_BY_CONCEPT = "concept"
TRAIT_GROUP_BY_ONTOLOGY = "ontology"
TRAIT_GROUP_BY_REPORTED = "reported"
TRAIT_GROUP_BY_VALUES = (TRAIT_GROUP_BY_CONCEPT, TRAIT_GROUP_BY_ONTOLOGY, TRAIT_GROUP_BY_REPORTED)


def normalize_trait_group_by(value: str | list[str] | None) -> str:
    """Accept a radio/segmented value and fall back to curated-concept grouping."""
    raw = value if isinstance(value, str) else (value[0] if value else TRAIT_GROUP_BY_CONCEPT)
    return raw if raw in TRAIT_GROUP_BY_VALUES else TRAIT_GROUP_BY_CONCEPT


def trait_group_label_expr(group_by: str) -> pl.Expr:
    """Polars expression for the By-Trait selector group label.

    ``concept`` (default) titles a curated score with its concept label and falls
    back to the ontology label for scores without a concept, exactly like
    :func:`_trait_group_key` groups computed rows.
    """
    reported = pl.col("trait_reported").fill_null("").cast(pl.Utf8)
    efo = pl.col("trait_efo").fill_null("").cast(pl.Utf8)
    mode = normalize_trait_group_by(group_by)
    if mode == TRAIT_GROUP_BY_REPORTED:
        return pl.when(reported != "").then(reported).otherwise(efo).alias("trait")
    ontology = pl.when(efo != "").then(efo).otherwise(reported)
    if mode == TRAIT_GROUP_BY_CONCEPT:
        concept = pl.col("concept_label").fill_null("").cast(pl.Utf8)
        return pl.when(concept != "").then(concept).otherwise(ontology).alias("trait")
    return ontology.alias("trait")


def trait_chart_cache_key(
    trait: str,
    model_scope: str,
    dashboard_population: str,
    group_by: str = TRAIT_GROUP_BY_ONTOLOGY,
) -> str:
    """Stable key for a rendered trait chart / HTML report."""
    return f"{trait}|{model_scope}|{dashboard_population}|{normalize_trait_group_by(group_by)}"


def get_cached_trait_chart(key: str) -> dict[str, Any] | None:
    cached = _TRAIT_CHART_CACHE.get(key)
    return dict(cached) if cached is not None else None


def store_cached_trait_chart(key: str, payload: dict[str, Any]) -> dict[str, Any]:
    _TRAIT_CHART_CACHE[key] = payload
    return payload


def clear_cached_trait_charts() -> None:
    _TRAIT_CHART_CACHE.clear()


def clear_chart_caches() -> None:
    """Drop rendered reports. The catalog invalidates distributions on refresh."""
    clear_cached_trait_charts()


def result_grid_height(row_count: int, max_visible_rows: int, grouped_headers: bool = False) -> str:
    """Return a CSS height that fits rows, headers, borders, and scrollbars."""
    visible_rows = min(max(row_count, 1), max_visible_rows)
    header_height = _RESULT_GRID_CHROME_HEIGHT_PX
    if grouped_headers:
        header_height += _RESULT_GRID_GROUP_HEADER_HEIGHT_PX
    return f"{header_height + visible_rows * _RESULT_GRID_ROW_HEIGHT_PX}px"


def native_superpopulation_from_ancestry(ancestry: str | None, fallback: str = "EUR") -> str:
    """Map PGS Catalog broad ancestry text to a 1000G superpopulation code."""
    text = (ancestry or "").strip().lower()
    fallback_code = fallback if fallback in SUPERPOPULATIONS else "EUR"
    if not text:
        return fallback_code
    if any(term in text for term in ("multi", "multiple", "mixed", "other", "not reported")):
        return fallback_code
    if "south asian" in text or "sas" in text:
        return "SAS"
    if "east asian" in text or "eas" in text or "chinese" in text or "japanese" in text or "korean" in text:
        return "EAS"
    if "afric" in text or "afr" in text:
        return "AFR"
    if "hispanic" in text or "latin" in text or "admixed american" in text or "american" in text or "amr" in text:
        return "AMR"
    if "europe" in text or "eur" in text or "white" in text or "caucasian" in text:
        return "EUR"
    return fallback_code


def reference_population_codes(
    primary: str | None,
    selected: Iterable[str],
) -> list[str]:
    """Return a de-duplicated list of reference populations to display."""
    codes: list[str] = []
    for code in [primary or "", *selected]:
        normalized = str(code).upper()
        if normalized in SUPERPOPULATIONS and normalized not in codes:
            codes.append(normalized)
    return codes


def pgs_native_superpopulation(
    best_perf_df: pl.DataFrame,
    pgs_id: str,
    fallback: str = "EUR",
) -> str:
    """Infer the closest 1000G reference population for a PGS model."""
    if "pgs_id" not in best_perf_df.columns or "ancestry_broad" not in best_perf_df.columns:
        return fallback if fallback in SUPERPOPULATIONS else "EUR"
    rows = best_perf_df.filter(pl.col("pgs_id") == pgs_id).select("ancestry_broad")
    if rows.height == 0:
        return fallback if fallback in SUPERPOPULATIONS else "EUR"
    return native_superpopulation_from_ancestry(rows.item(0, 0), fallback=fallback)


def _resolve_cache_dir() -> Path:
    raw = os.environ.get("PRS_CACHE_DIR", "")
    if raw:
        return Path(raw)
    return resolve_cache_dir()


def _resolve_preloaded_vcf_path() -> Path | None:
    """Return the optional local VCF path used for fast UI testing."""
    if os.environ.get("PRS_UI_PRESELECT_ENABLED") != "1":
        return None
    raw = os.environ.get("PRS_UI_PRESELECT_VCF", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def _resolve_preselect_query() -> str:
    """Return the optional startup score-selection query."""
    if os.environ.get("PRS_UI_PRESELECT_ENABLED") != "1":
        return ""
    return os.environ.get("PRS_UI_PRESELECT_QUERY", "").strip()


def _compute_score_column_overrides() -> dict[str, dict[str, Any]]:
    """Column overrides for the compute score selection grid."""
    return {
        "pgs_id": {
            "width": 130,
            "cellRendererType": "url",
            "cellRendererConfig": {
                "baseUrl": "https://www.pgscatalog.org/score/",
                "suffixUrl": "/",
                "color": "#1565c0",
            },
        },
        "trait_reported": {"minWidth": 150, "flex": 2, "headerName": "Trait"},
        "quality_label": {
            "width": 100,
            "headerName": "Grade",
            "cellRendererType": "badge",
            "cellRendererConfig": {
                "colorMap": {
                    "High": "#2e7d32",
                    "Normal": "#1565c0",
                    "Moderate": "#f57f17",
                    "Low": "#c62828",
                },
                "bgColorMap": {
                    "High": "#e8f5e9",
                    "Normal": "#e3f2fd",
                    "Moderate": "#fff3e0",
                    "Low": "#ffebee",
                },
            },
        },
        "weight_type": {"width": 100, "headerName": "Weight"},
        "n_variants": {"width": 100, "headerName": "N var"},
        "trait_efo": {"minWidth": 130, "flex": 1, "headerName": "Trait EFO"},
        "citation": {"minWidth": 120, "flex": 1, "headerName": "Citation"},
        "pmid": {
            "width": 110,
            "headerName": "PubMed",
            "cellRendererType": "url",
            "cellRendererConfig": {
                "baseUrl": "https://pubmed.ncbi.nlm.nih.gov/",
                "suffixUrl": "/",
                "color": "#1565c0",
            },
        },
        "release_date": {"width": 110},
        "trait_efo_id": {
            "width": 130,
            "cellRendererType": "url",
            "cellRendererConfig": {
                "baseUrl": "http://www.ebi.ac.uk/efo/",
                "color": "#1565c0",
            },
        },
        "quality_score": {"width": 80, "headerName": "Score"},
        "score_source": {
            "width": 110,
            "headerName": "Source",
            "cellRendererType": "badge",
            "cellRendererConfig": {
                "colorMap": {
                    "Harmonized": "#e65100",
                    "Native": "#2e7d32",
                },
                "bgColorMap": {
                    "Harmonized": "#fff3e0",
                    "Native": "#e8f5e9",
                },
            },
        },
        "reference_audit_label": {
            "width": 120,
            "headerName": "Ref. Audit",
            "cellRendererType": "badge",
            "cellRendererConfig": {
                "colorMap": {
                    "OK": "#2e7d32",
                    "Warnings": "#e65100",
                    "Errors": "#c62828",
                },
                "bgColorMap": {
                    "OK": "#e8f5e9",
                    "Warnings": "#fff3e0",
                    "Errors": "#ffebee",
                },
            },
        },
        "reference_audit_detail": {
            "minWidth": 260,
            "flex": 1,
            "headerName": "Audit Detail",
        },
        "genome_build": {"width": 100, "headerName": "Original Build"},
        "pgp_id": {
            "width": 120,
            "cellRendererType": "url",
            "cellRendererConfig": {
                "baseUrl": "https://www.pgscatalog.org/publication/",
                "suffixUrl": "/",
                "color": "#1565c0",
            },
        },
        "higher_percentile_means": {
            "minWidth": 240,
            "flex": 1,
            "headerName": "Higher score means",
            "description": "Curated from the score's paper; empty when the direction is not curated yet.",
        },
        "curation_status": {
            "width": 130,
            "headerName": "Direction",
            "cellRendererType": "badge",
            "cellRendererConfig": {
                "colorMap": {"resolved": "#1565c0", "in_review": "#e65100", "no_direction": "#e65100"},
                "bgColorMap": {"resolved": "#e3f2fd", "in_review": "#fff3e0", "no_direction": "#fff3e0"},
            },
        },
        "concept_label": {"minWidth": 160, "headerName": "Curated concept"},
        # hidden columns
        "is_harmonized": {"hide": True},
        "name": {"hide": True},
        "ftp_link": {"hide": True},
        "ftp_link_ebi": {"hide": True},
        "scoring_parquet_filename": {"hide": True},
        "scoring_parquet_path": {"hide": True},
        **{
            column: {"hide": True}
            for column in SCORE_DIRECTION_COLUMNS
            if column not in ("higher_percentile_means", "curation_status", "concept_label")
        },
    }


_catalog = PRSCatalog(cache_dir=_resolve_cache_dir())


def _reference_audit_issue_text(issue_codes: str | list[str]) -> str:
    """Return citizen-readable text for reference audit issue codes."""
    if isinstance(issue_codes, str):
        raw_codes = [code.strip() for code in issue_codes.split(",") if code.strip()]
    else:
        raw_codes = [str(code).strip() for code in issue_codes if str(code).strip()]
    labels = [_REFERENCE_AUDIT_ISSUE_LABELS.get(code, code.replace("_", " ")) for code in raw_codes]
    return "; ".join(dict.fromkeys(labels))


def _reference_audit_grid_frame(catalog: PRSCatalog) -> pl.LazyFrame:
    """Aggregate reference audit sidecar rows to one display row per PGS ID."""
    issue_path = catalog.percentiles_dir / "1000g_distribution_quality_issues.parquet"
    catalog._track_local_file(issue_path)
    schema = {
        "pgs_id": pl.Utf8,
        "reference_audit_label": pl.Utf8,
        "reference_audit_detail": pl.Utf8,
        "reference_audit_warning_count": pl.Int64,
        "reference_audit_error_count": pl.Int64,
    }
    if not issue_path.exists():
        return pl.LazyFrame(schema=schema)

    issue_df = pl.read_parquet(issue_path)
    if issue_df.is_empty():
        return pl.LazyFrame(schema=schema)

    grouped = issue_df.group_by("pgs_id", maintain_order=True).agg(
        (pl.col("severity") == "WARN").sum().alias("warnings"),
        (pl.col("severity") == "ERROR").sum().alias("errors"),
        pl.col("issue").unique().sort(),
    )
    rows: list[dict[str, object]] = []
    for pgs_id_value, warning_count, error_count, issue_codes in grouped.iter_rows():
        label = "Errors" if error_count > 0 else "Warnings" if warning_count > 0 else "OK"
        rows.append({
            "pgs_id": str(pgs_id_value),
            "reference_audit_label": label,
            "reference_audit_detail": _reference_audit_issue_text(issue_codes),
            "reference_audit_warning_count": warning_count,
            "reference_audit_error_count": error_count,
        })
    return pl.DataFrame(rows, schema=schema).lazy()


def _enrich_scores_for_grid(lf: pl.LazyFrame, catalog: PRSCatalog) -> pl.LazyFrame:
    """Rename pre-computed quality column, add source badge, and join publication citations."""
    lf = lf.rename({"synthetic_score": "quality_score"}).drop("combined_quality_score")

    if "is_harmonized" in lf.collect_schema().names():
        lf = lf.with_columns(
            pl.when(pl.col("is_harmonized"))
            .then(pl.lit("Harmonized"))
            .otherwise(pl.lit("Native"))
            .alias("score_source"),
        )

    audit = catalog._cached(("ui_audit",), lambda: _reference_audit_grid_frame(catalog).collect())
    lf = lf.join(audit.lazy(), on="pgs_id", how="left")
    lf = lf.with_columns([
        pl.col("reference_audit_label").fill_null("OK"),
        pl.col("reference_audit_detail").fill_null(""),
        pl.col("reference_audit_warning_count").fill_null(0),
        pl.col("reference_audit_error_count").fill_null(0),
    ])

    publication_defaults = {
        "citation": "",
        "publication_title": "",
        "publication_journal": "",
        "publication_date": "",
        "publication_pmid": "",
        "publication_doi": "",
    }
    pubs = catalog.publications()
    if pubs is None:
        return lf.with_columns([
            pl.lit(value).alias(name)
            for name, value in publication_defaults.items()
        ])

    pubs_cols = pubs.select(
        "pgp_id",
        pl.concat_str([
            pl.col("first_author").fill_null(""),
            pl.lit(" ("),
            pl.col("date_publication").cast(pl.Utf8).fill_null(""),
            pl.lit(")"),
        ]).alias("citation"),
        pl.col("title").fill_null("").alias("publication_title"),
        pl.col("journal").fill_null("").alias("publication_journal"),
        pl.col("date_publication").cast(pl.Utf8).fill_null("").alias("publication_date"),
        pl.col("pmid").cast(pl.Utf8).fill_null("").alias("publication_pmid"),
        pl.col("doi").fill_null("").alias("publication_doi"),
    )
    lf = lf.join(pubs_cols, on="pgp_id", how="left")
    lf = lf.with_columns([
        pl.col(name).fill_null(value).alias(name)
        for name, value in publication_defaults.items()
    ])
    return lf


def compute_scores_grid_frame(
    catalog: PRSCatalog, genome_build: str, include_harmonized: bool, query: str = "",
) -> pl.DataFrame:
    """Filter a shared materialized grid without caching arbitrary visitor queries."""
    catalog._check_curation_age()
    frame = catalog._cached(
        ("ui_scores", genome_build, include_harmonized),
        lambda: _enrich_scores_for_grid(catalog.scores(genome_build, include_harmonized), catalog).collect(),
    )
    if not query.strip():
        return frame.clone()
    ids = catalog.search(query, genome_build, include_harmonized).select("pgs_id").collect()["pgs_id"]
    return frame.filter(pl.col("pgs_id").is_in(ids.implode()))


def _build_trait_groups(
    catalog: PRSCatalog, genome_build: str, include_harmonized: bool, group_by: str,
) -> pl.DataFrame:
    df = compute_scores_grid_frame(catalog, genome_build, include_harmonized).with_columns(
        trait_group_label_expr(group_by),
    )
    grouped = df.group_by("trait").agg(
        pl.col("pgs_id").count().alias("n_models"),
        (pl.col("curation_status") == "resolved").sum().cast(pl.Int64).alias("n_curated"),
        pl.col("pgs_id").alias("_pgs_list"),
        pl.col("trait_efo_id").first().alias("trait_efo_id"),
        pl.col("n_variants").mean().cast(pl.Int64).alias("avg_variants"),
        pl.col("n_variants").min().alias("min_variants"),
        pl.col("n_variants").max().alias("max_variants"),
        (pl.col("quality_label") == "High").sum().cast(pl.Int64).alias("n_high"),
        (pl.col("quality_label") == "Normal").sum().cast(pl.Int64).alias("n_normal"),
        (pl.col("quality_label") == "Moderate").sum().cast(pl.Int64).alias("n_moderate"),
        (pl.col("quality_label") == "Low").sum().cast(pl.Int64).alias("n_low"),
    ).sort("n_models", descending=True)

    aliases = group_aliases(catalog.search_terms(), df.select("pgs_id", "trait"))
    result = (
        grouped.with_columns(
            pl.col("_pgs_list").list.join(", ").alias("pgs_ids"),
        )
        .drop("_pgs_list")
        .join(aliases, on="trait", how="left")
        .with_columns(pl.col("also_known_as").fill_null(""))
    )

    for col in ("n_high", "n_normal", "n_moderate", "n_low"):
        result = result.with_columns(
            pl.when(pl.col(col) == 0).then(None).otherwise(pl.col(col)).alias(col),
        )

    result = result.select(
        "trait", "also_known_as", "n_models", "n_curated", "n_high", "n_normal", "n_moderate", "n_low",
        "avg_variants", "min_variants", "max_variants",
        "pgs_ids", "trait_efo_id",
    )

    return result


def trait_group_frame(
    catalog: PRSCatalog, genome_build: str, include_harmonized: bool, group_by: str, query: str = "",
) -> pl.DataFrame:
    """Keep the whole group when its label or any member score matches."""
    mode = normalize_trait_group_by(group_by)
    catalog._check_curation_age()
    groups = catalog._cached(
        ("ui_traits", genome_build, include_harmonized, mode),
        lambda: _build_trait_groups(catalog, genome_build, include_harmonized, mode),
    )
    term = query.strip()
    if not term:
        return groups.clone()
    ids = catalog.search(term, genome_build, include_harmonized).select("pgs_id").collect()["pgs_id"]
    return groups.filter(
        pl.col("trait").str.to_lowercase().str.contains(term.lower(), literal=True)
        | pl.col("pgs_ids").str.split(", ").list.eval(pl.element().is_in(ids.implode())).list.any()
    )


def _needs_selector_warmup(catalog: PRSCatalog, build: str, harmonized: bool) -> bool:
    """Defer a cold Reflex event. Plain synchronous callers can build directly."""
    if ("ui_ready", build, harmonized) in catalog._derived:
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def warm_prs_ui_caches(
    catalog: PRSCatalog | None = None,
    genome_builds: tuple[str, ...] = ("GRCh38",),
    include_harmonized: tuple[bool, ...] = (True, False),
    *,
    resolve_aliases: bool = True,
) -> None:
    """Prepare both selector grids in a worker, independent of Reflex state."""
    if catalog is None:
        catalog = _catalog
    catalog.warm_ui_caches(genome_builds, include_harmonized)
    for build in genome_builds:
        for harmonized in include_harmonized:
            catalog._cached(
                ("ui_ready", build, harmonized),
                lambda: _warm_selector_pair(catalog, build, harmonized),
            )
    if resolve_aliases:
        catalog.start_alias_warmup()


def _warm_selector_pair(catalog: PRSCatalog, build: str, harmonized: bool) -> None:
    catalog._search_text()
    for mode in TRAIT_GROUP_BY_VALUES:
        trait_group_frame(catalog, build, harmonized, mode)


def _one_decimal(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else ""


def _chart_note(row: dict[str, Any]) -> str:
    """Why the chart's percentile is not the row's: the chart always draws the real people's curve."""
    people = row.get("percentile_reference_panel")
    if row.get("percentile_method") != PercentileBasis.THEORETICAL.value or not people:
        return ""
    return (
        f"The chart always shows real people, where you are at {people}. "
        f"The {row.get('percentile')} here is the calculated percentile, chosen under \"Percentile from\"."
    )


def row_with_other_basis(row: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """``row`` carrying the fields ``other``, the same result under the other percentile basis, has different."""
    return {**row, "other_basis": {key: value for key, value in other.items() if row.get(key) != value}}


def rows_on_basis(rows: list[dict[str, Any]], basis: str) -> list[dict[str, Any]]:
    """The rows led by ``basis`` (``PercentileBasis``), swapped without recomputing.

    A row that has only one percentile keeps it, whichever basis is chosen.
    """
    out = []
    for row in rows:
        other = row.get("other_basis") or {}
        if other and row.get("percentile_basis") != basis:
            swapped = {**row, **other}
            swapped["other_basis"] = {key: row.get(key) for key in other}
            row = swapped
        out.append(row)
    return out


def _enriched_to_row_dict(enriched: Any) -> dict[str, Any]:
    """Convert an ``EnrichedPRSResult`` to the dict format ``_build_prs_results_grid`` expects.

    Bridges the typed enrichment model to the stringly-typed dict the grid
    builder and CSV export consume.
    """
    row: dict[str, Any] = {
        "pgs_id": enriched.pgs_id,
        "trait": enriched.trait_reported or enriched.trait,
        "trait_reported": enriched.trait_reported or enriched.trait,
        "trait_efo": enriched.trait_efo,
        "trait_efo_id": enriched.trait_efo_id,
        "score": enriched.score,
        "percentile": f"{enriched.percentile:.1f}" if enriched.percentile is not None else "",
        "percentile_method": enriched.percentile_method,
        "percentile_basis": enriched.percentile_basis.value,
        "percentile_reference_panel": _one_decimal(enriched.percentile_reference_panel),
        "percentile_theoretical": _one_decimal(enriched.percentile_theoretical),
        "percentile_reliable": enriched.percentile_reliable,
        "percentile_caveat": enriched.percentile_caveat,
        "weight_mass_coverage": enriched.weight_mass_coverage,
        "z_score": enriched.z_score,
        "reference_mean": enriched.reference_mean,
        "reference_std": enriched.reference_std,
        "reference_panel_ancestry": enriched.reference_panel_ancestry,
        "reference_panel": enriched.reference_panel,
        "has_allele_frequencies": enriched.has_allele_frequencies,
        "match_rate": enriched.match_rate,
        "match_color": enriched.match_color,
        "variants_matched": enriched.variants_matched,
        "variants_total": enriched.variants_total,
        "variants_observed": enriched.variants_observed,
        "variants_assumed_hom_ref": enriched.variants_assumed_hom_ref,
        "variants_unscorable_absent": enriched.variants_unscorable_absent,
        "variants_no_call": enriched.variants_no_call,
        "genotype_input_mode": enriched.genotype_input_mode,
        "detected_genome_build": enriched.detected_genome_build,
        "build_mismatch": enriched.build_mismatch,
        "effect_size": enriched.effect_size,
        "classification": enriched.classification,
        "auroc": f"{enriched.auroc:.3f}" if enriched.auroc is not None else "",
        "quality_label": enriched.quality_label,
        "quality_color": enriched.quality_color,
        "summary": enriched.summary,
        "ancestry": enriched.ancestry,
        "selected_ancestry": enriched.selected_ancestry,
        "n_individuals": enriched.n_individuals,
        "synthetic_quality": enriched.synthetic_quality,
        "synthetic_quality_label": enriched.synthetic_quality_label,
        "synthetic_quality_color": enriched.synthetic_quality_color,
        "quality_tier": enriched.quality_tier,
        "quality_tier_metric": enriched.quality_tier_metric,
        "is_harmonized": enriched.is_harmonized,
        "risk_level": enriched.risk_level,
        "risk_level_color": enriched.risk_level_color,
        "risk_hint": enriched.risk_hint,
        "all_population_percentiles": enriched.all_population_percentiles,
        "reference_status": enriched.reference_status,
        "reference_source": enriched.reference_source,
        "reference_source_code": enriched.reference_source_code,
        "reference_audit_status": enriched.reference_audit_status,
        "reference_audit_warning_count": enriched.reference_audit_warning_count,
        "reference_audit_error_count": enriched.reference_audit_error_count,
        "reference_audit_issues": enriched.reference_audit_issues,
        "absolute_risk": enriched.absolute_risk_text,
        "absolute_risk_percent": enriched.absolute_risk_percent,
        "population_average_percent": enriched.population_average_percent,
        "risk_ratio_value": enriched.risk_ratio_value,
        "absolute_risk_method": enriched.absolute_risk_method,
        "absolute_risk_detail": enriched.absolute_risk_detail,
        "absolute_risk_status": enriched.absolute_risk_status,
        "odds_ratio_vs_average": enriched.odds_ratio_vs_average,
        "prevalence_basis": enriched.prevalence_basis,
        "karyotype": enriched.karyotype,
        "heritability": enriched.heritability,
        "heritability_detail": enriched.heritability_detail,
        "heritability_metrics": enriched.heritability_metrics,
        "risk_agreement": enriched.risk_agreement,
        "risk_estimates_by_method": enriched.risk_estimates_by_method,
        "risk_estimate_methods": enriched.risk_estimate_methods,
    }
    for sp in ("AFR", "AMR", "EAS", "EUR", "SAS"):
        val = getattr(enriched, f"pct_{sp}", None)
        row[f"pct_{sp}"] = f"{val:.1f}" if val is not None else ""
    for column in SCORE_DIRECTION_COLUMNS:
        row[column] = getattr(enriched, column, None)
    return row


def _parse_percent_text(value: Any) -> float | None:
    """Extract the first percentage-like number from a UI text field."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    token = text.split("%", maxsplit=1)[0].split()[-1]
    try:
        return float(token)
    except ValueError:
        return None


def _parse_risk_ratio(value: Any) -> float | None:
    """Parse a ``"1.23x"`` risk-vs-average display string into a float."""
    if value is None:
        return None
    text = str(value).strip().rstrip("xX").strip()
    if not text or text == "N/A":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _median(values: list[float]) -> float | None:
    """Return the median of a non-empty numeric list."""
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _mean(values: list[float]) -> float | None:
    """Return the arithmetic mean of a non-empty numeric list."""
    if not values:
        return None
    return sum(values) / len(values)


def _std(values: list[float]) -> float | None:
    """Return sample standard deviation when at least two values exist."""
    if len(values) < 2:
        return None
    avg = sum(values) / len(values)
    variance = sum((value - avg) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _unique_nonempty_values(rows: list[dict[str, Any]], field: str) -> list[str]:
    """Return distinct non-empty string values while preserving first-seen order."""
    seen: set[str] = set()
    values: list[str] = []
    for row in rows:
        value = str(row.get(field) or "").strip()
        if not value:
            continue
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        values.append(value)
    return values


def sample_color(index: int) -> str:
    """Stable per-sample color, identical to the CLI multi-sample palette."""
    return SAMPLE_COLORS[index % len(SAMPLE_COLORS)]


def sample_label_from_path(path: str) -> str:
    """Derive a sample label from a genotype file path (CLI stem convention).

    Mirrors the CLI's ``_parse_vcf_spec`` fallback: the file stem with
    ``.parquet`` / ``.vcf`` / ``.hard-filtered`` / ``.g`` suffixes stripped.
    """
    name = Path(path).name
    for suffix in (".normalized.parquet", ".parquet", ".gz", ".vcf", ".hard-filtered", ".g"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name or Path(path).stem


def majority_detected_superpopulation(samples: Iterable[dict[str, Any]]) -> str:
    """Return the most common detected 1000G superpopulation across *samples*.

    Ties keep the earliest sample's population. ``UNKNOWN`` / missing labels
    are ignored. Empty string when nothing was detected.
    """
    counts: dict[str, int] = {}
    order: list[str] = []
    for sample in samples:
        code = str(sample.get("ancestry") or "").upper()
        if code not in SUPERPOPULATIONS:
            continue
        if code not in counts:
            order.append(code)
        counts[code] = counts.get(code, 0) + 1
    if not counts:
        return ""
    best = max(counts.values())
    for code in order:
        if counts[code] == best:
            return code
    return ""


def _ancestry_chip_text(sample: dict[str, Any]) -> str:
    """Compact inferred-ancestry text for a sample chip (e.g. ``EUR 97% · CEU 55%``).

    Empty when the source did not run (or could not run) ancestry autodetection.
    """
    superpop = str(sample.get("ancestry") or "")
    if not superpop or superpop == "UNKNOWN":
        return ""
    confidence = float(sample.get("ancestry_confidence") or 0.0)
    fine = str(sample.get("fine_population") or "")
    fine_confidence = float(sample.get("fine_confidence") or 0.0)
    text = f"{superpop} {confidence:.0%}" if confidence > 0 else superpop
    if not fine:
        return text
    fine_text = f"{fine} {fine_confidence:.0%}" if fine_confidence > 0 else fine
    return f"{text} · {fine_text}"


def _result_sample(row: dict[str, Any]) -> str:
    """Sample label carried on a PRS result row (empty for single-sample runs)."""
    return str(row.get("sample") or "")


def _result_row_key(row: dict[str, Any]) -> tuple[str, str]:
    """Stable cache key for one displayed PRS row: ``(pgs_id, sample)``."""
    return (str(row.get("pgs_id") or ""), _result_sample(row))


def restoration_cache_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """``(pgs_id, sample)`` keys present in a recovered or unrestored result cache."""
    return {_result_row_key(row) for row in rows if row.get("pgs_id")}


def missing_restoration_keys(
    cached: list[dict[str, Any]],
    pgs_ids: list[str],
    sample_labels: list[str],
) -> list[tuple[str, str]]:
    """Return selected ``(pgs_id, sample)`` pairs not already stored in *cached*.

    An empty ``sample_labels`` list means a single-sample run (empty sample tag),
    matching ``_iter_sample_genotypes``.
    """
    have = restoration_cache_keys(cached)
    labels = sample_labels if sample_labels else [""]
    missing: list[tuple[str, str]] = []
    for label in labels:
        for pgs_id in pgs_ids:
            key = (pgs_id, label)
            if key not in have:
                missing.append(key)
    return missing


def _ordered_sample_labels(rows: list[dict[str, Any]]) -> list[str]:
    """Distinct sample labels across result rows, preserving first-seen order."""
    return list(dict.fromkeys(_result_sample(row) for row in rows))


def _group_rows_by_sample(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group result rows into ``{sample_label: rows}`` preserving sample order."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_result_sample(row), []).append(row)
    return grouped


def _sample_field_suffix(index: int) -> str:
    """Stable grid-field suffix for a sample column (positional, not the label)."""
    return f"s{index}"


def _merge_prs_results(existing: list[dict], new_rows: list[dict]) -> list[dict]:
    """Prepend new PRS rows while replacing older rows for the same (PGS ID, sample)."""
    new_keys = {
        (str(row.get("pgs_id") or ""), _result_sample(row))
        for row in new_rows
        if row.get("pgs_id")
    }
    preserved = [
        row
        for row in existing
        if (str(row.get("pgs_id") or ""), _result_sample(row)) not in new_keys
    ]
    return [*new_rows, *preserved]


def _concise_trait_label(value: str) -> str:
    """Collapse ontology labels that have an appended reported-trait alias list."""
    label = value.strip()
    if not label.endswith(")"):
        return label

    for idx in (pos for pos in range(len(label)) if label.startswith(" (", pos)):
        suffix = label[idx + 2:-1]
        if ";" in suffix or suffix.startswith("+") or " more" in suffix:
            return label[:idx].strip()
    return label


def _row_reported_trait(row: dict[str, Any]) -> str:
    """Catalog reported phenotype from a result row."""
    return str(row.get("trait_reported") or row.get("trait") or "").strip()


def _trait_group_key(
    row: dict[str, Any],
    group_by: str = TRAIT_GROUP_BY_ONTOLOGY,
) -> str:
    """Grouping key for a PRS result row.

    Default (``ontology``) matches the trait *selector*: the ``trait_efo`` label,
    falling back to the reported phenotype. ``reported`` splits opposite study
    outcomes that share one mapped term. It deliberately does NOT key on
    ``trait_efo_id``: a selected group whose members don't all carry an EFO id
    (some empty, some present) would otherwise fragment into several summary rows,
    and a partially-computed group would lose members across rows.
    """
    reported = _row_reported_trait(row)
    mode = normalize_trait_group_by(group_by)
    if mode == TRAIT_GROUP_BY_REPORTED:
        key = reported or str(row.get("trait_efo") or "Unlabeled trait").strip()
        return key.casefold()
    concept = str(row.get("concept_label") or "").strip()
    if mode == TRAIT_GROUP_BY_CONCEPT and concept:
        return concept.casefold()
    key = str(row.get("trait_efo") or "").strip()
    if not key:
        key = reported or "Unlabeled trait"
    return key.casefold()


def _group_prs_rows_by_trait(
    rows: list[dict[str, Any]],
    group_by: str = TRAIT_GROUP_BY_ONTOLOGY,
) -> list[list[dict[str, Any]]]:
    """Group PRS result rows into trait groups, preserving first-seen order."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_trait_group_key(row, group_by), []).append(row)
    return list(grouped.values())


def _trait_group_display_label(
    rows: list[dict[str, Any]],
    group_by: str = TRAIT_GROUP_BY_ONTOLOGY,
) -> tuple[str, list[str]]:
    """Build an honest label for a grouped trait summary row.

    Ontology grouping keeps the mapped term as the title and carries reported
    aliases for the detail panel. Reported grouping titles the row with the
    study phenotype so opposite bins are not averaged together.
    """
    efo_labels = _unique_nonempty_values(rows, "trait_efo")
    reported_traits = (
        _unique_nonempty_values(rows, "trait_reported")
        or _unique_nonempty_values(rows, "trait")
    )
    if normalize_trait_group_by(group_by) == TRAIT_GROUP_BY_REPORTED:
        label = (
            _concise_trait_label(reported_traits[0])
            if reported_traits
            else _concise_trait_label(efo_labels[0])
            if efo_labels
            else "Unlabeled trait"
        )
        return label, reported_traits
    concept_labels = _unique_nonempty_values(rows, "concept_label")
    if normalize_trait_group_by(group_by) == TRAIT_GROUP_BY_CONCEPT and concept_labels:
        return concept_labels[0], reported_traits
    label = (
        _concise_trait_label(efo_labels[0])
        if efo_labels
        else _concise_trait_label(reported_traits[0])
        if reported_traits
        else "Unlabeled trait"
    )
    return label, reported_traits


def _percentile_tone(percentile: float | None) -> str:
    """Tone for a percentile with no curated direction (high = more of the reported trait).

    Rows with a curated direction use ``score_direction.direction_tone`` instead.
    """
    return legacy_percentile_tone(percentile)


def _stats_percentile_tone(stats: Any, percentile: float | None) -> str:
    """Tone for a trait-summary percentile: the concept valence on a curated axis, legacy otherwise."""
    if percentile is None:
        return "neutral"
    if stats.axis_aligned:
        return axis_tone(percentile, stats.curated_valence)
    return _percentile_tone(percentile)


def _percentile_summary(percentile: float | None) -> str:
    """Plain-language explanation for what a percentile band means."""
    if percentile is None:
        return (
            "No percentile is available, so the raw PRS cannot be interpreted "
            "against a population reference."
        )
    if percentile >= 90:
        return (
            "This score is in the high tail of the reference population. "
            "It suggests elevated inherited predisposition, not a diagnosis."
        )
    if percentile >= 75:
        return (
            "This score is above the usual middle range of the reference population. "
            "For most PRS models, that means more inherited predisposition than average, "
            "but it is not a diagnosis and should be read together with model quality and model coverage."
        )
    if percentile < 25:
        return (
            "This score is below the usual middle range. For most PRS models, "
            "that means lower inherited predisposition than average."
        )
    return "This score is within the broad middle range of the reference population."


def _percentile_badge_label(percentile: float | None) -> str:
    """Short label for compact detail-panel badges."""
    if percentile is None:
        return "No percentile available"
    if percentile >= 90:
        return "High tail (90th+)"
    if percentile >= 75:
        return "Above usual range"
    if percentile < 25:
        return "Below usual range"
    return "Usual middle range"


def _quality_tone(label: str) -> str:
    """Semantic tone for PRS model quality labels."""
    normalized = label.strip().lower()
    if normalized == "high":
        return "good"
    if normalized == "moderate":
        return "warning"
    if normalized in {"low", "very low"}:
        return "danger"
    return "neutral"


def _synthetic_quality_tone(label: str) -> str:
    """Semantic tone derived from classify_synthetic_quality labels."""
    normalized = label.strip().lower()
    if normalized == "high":
        return "good"
    if normalized == "normal":
        return "info"
    if normalized == "moderate":
        return "warning"
    if normalized == "low":
        return "danger"
    return "neutral"


def _trait_signal_tone(signal: str) -> str:
    """Semantic tone for the trait-level overall_signal label."""
    return {
        "Consistently elevated": "danger",
        "Elevated in some models": "warning",
        "Mixed": "warning",
        "Possible outlier": "warning",
        "Only one model": "neutral",
        "Mostly average": "good",
        "Consistently high (favourable)": "good",
        "High in some models (favourable)": "good",
        "Consistently high": "info",
        "High in some models": "info",
    }.get(signal, "neutral")


_CURATION_BADGE_COLORS: dict[str, tuple[str, str]] = {
    "Curated": ("#1565c0", "#e3f2fd"),
    "Curated · verified": ("#2e7d32", "#e8f5e9"),
    "Curated · inverted deposit": ("#e65100", "#fff3e0"),
    "In review": ("#e65100", "#fff3e0"),
    "No direction": ("#e65100", "#fff3e0"),
    "Not curated": ("#757575", "#f5f5f5"),
}
_CURATION_BADGE_STYLE: dict[str, dict[str, str]] = {
    "colorMap": {label: fg for label, (fg, _bg) in _CURATION_BADGE_COLORS.items()},
    "bgColorMap": {label: bg for label, (_fg, bg) in _CURATION_BADGE_COLORS.items()},
}

_FAVOURABLE_SIGNALS: dict[str, str] = {
    "Consistently elevated": "Consistently high (favourable)",
    "Elevated in some models": "High in some models (favourable)",
}
_NEUTRAL_SIGNALS: dict[str, str] = {
    "Consistently elevated": "Consistently high",
    "Elevated in some models": "High in some models",
}


def curated_trait_signal(signal: str, axis_aligned: bool, valence: str) -> str:
    """Reword "elevated" on a curated axis whose high end is not the unwanted one.

    Only an ``undesirable`` axis (or an uncurated group) keeps the alarming
    "elevated" wording; a desirable axis reads "favourable", neutral and
    context-dependent axes read plain "high".
    """
    if not axis_aligned or valence == "undesirable":
        return signal
    if valence == "desirable":
        return _FAVOURABLE_SIGNALS.get(signal, signal)
    return _NEUTRAL_SIGNALS.get(signal, signal)


def _trait_consistency_tone(consistency: str) -> str:
    """Semantic tone for the trait-level inter-model consistency label."""
    return {
        "Consistent": "good",
        "Some variation": "warning",
        "Wide spread": "danger",
        "Possible outlier": "warning",
        "Only one model": "neutral",
    }.get(consistency, "neutral")


_QUALITY_SHAPE_MAP: dict[str, str] = {
    "high": "star",
    "normal": "pentagon",
    "moderate": "square",
    "low": "triangle-down",
}

_BELL_GREEN = "#2e7d32"
_BELL_GREY = "#9e9e9e"
_BELL_RED = "#c62828"


def _quality_marker_shape(quality_label: str) -> str:
    """Map synthetic quality label to a Plotly marker base shape."""
    return _QUALITY_SHAPE_MAP.get(quality_label.strip().lower(), "circle")


def _bell_curve_marker(
    base_shape: str,
    pct: float,
    is_outlier: bool,
    match_rate: float = 100.0,
) -> tuple[str, str]:
    """Determine bell curve marker symbol and color.

    Returns (plotly_symbol, hex_color):
        - Outlier: ``{shape}-open``, red
        - In average range (25-75th pctl) with >=50% coverage: ``{shape}`` (filled), green
        - Extreme or low coverage: ``{shape}-dot``, grey
    """
    if is_outlier:
        return f"{base_shape}-open", _BELL_RED
    if match_rate < 50.0:
        return f"{base_shape}-dot", _BELL_GREY
    if 25 <= pct <= 75:
        return base_shape, _BELL_GREEN
    return f"{base_shape}-dot", _BELL_GREY


def _match_rate_tone(match_rate: float) -> str:
    """Return display tone for per-model coverage."""
    if match_rate >= 50.0:
        return "good"
    if match_rate >= 25.0:
        return "warning"
    return "danger"


#: Plain words for a withheld absolute risk and the odds ratio kept in its place (#19).
NO_POPULATION_PREVALENCE_HINT = (
    "No population prevalence for this trait, only a study's share of cases, "
    "so no absolute figure is given"
)
SEX_SPECIFIC_PREVALENCE_HINT = (
    "The population figure for this trait is for one sex only, and this sample is of the other "
    "or its sex could not be determined, so no absolute figure is given"
)


SEVERAL_TRAITS_HINT = (
    "The PGS Catalog maps this score to several traits at once, and the population figure is for one of them, "
    "so no absolute figure is given"
)


def _withheld_risk_hint(row: dict[str, Any]) -> str:
    """Why a row has no absolute figure."""
    status = row.get("absolute_risk_status")
    if status == AbsoluteRiskStatus.WITHHELD_SEVERAL_TRAITS.value:
        return SEVERAL_TRAITS_HINT
    sex_specific = status == AbsoluteRiskStatus.WITHHELD_SEX_SPECIFIC.value
    return SEX_SPECIFIC_PREVALENCE_HINT if sex_specific else NO_POPULATION_PREVALENCE_HINT


ODDS_VS_AVERAGE_HINT = (
    "Your odds of the trait divided by the odds of a person at the population average; "
    "it needs no prevalence. 1.00x = average"
)


def _absolute_risk_tone(user_pct: float | None, risk_ratio: float | None) -> str:
    """Semantic tone for absolute-risk context, not just PRS percentile."""
    if user_pct is None:
        return "neutral"
    if user_pct >= 10.0 or (risk_ratio is not None and risk_ratio >= 3.0 and user_pct >= 5.0):
        return "danger"
    if user_pct >= 5.0 or (risk_ratio is not None and risk_ratio >= 2.0):
        return "warning"
    if user_pct < 2.0 and risk_ratio is not None and risk_ratio >= 1.5:
        return "info"
    if user_pct < 2.0:
        return "good"
    return "info"


def _absolute_risk_takeaway(
    trait: str,
    percentile: float | None,
    user_pct: float | None,
    pop_pct: float | None,
    risk_ratio: float | None = None,
) -> str:
    """One-sentence citizen-facing summary for the expanded result panel."""
    if user_pct is None:
        return _percentile_summary(percentile)

    trait_label = trait or "this trait"
    if pop_pct is None:
        return (
            f"Your estimated absolute risk for {trait_label} is {user_pct:.1f}%. "
            "Read this together with PRS percentile, model quality, and model coverage."
        )

    if user_pct < 2.0:
        ratio_part = ""
        if risk_ratio is not None and risk_ratio >= 1.5:
            ratio_part = (
                f" That is {risk_ratio:.1f}x the population average — "
                f"relatively elevated, but still a low probability in absolute terms."
            )
        elif risk_ratio is not None and risk_ratio > 1.0:
            ratio_part = (
                f" That is {risk_ratio:.1f}x the population average."
            )
        return (
            f"Your estimated absolute risk for {trait_label} is {user_pct:.1f}% "
            f"(population average {pop_pct:.1f}%).{ratio_part}"
        )
    return (
        f"Your estimated absolute risk for {trait_label} is {user_pct:.1f}% "
        f"compared with a population average of {pop_pct:.1f}%."
    )


def _basis_note(row: dict[str, Any]) -> str:
    """What the population figure counts, appended to a risk card's label (#22)."""
    basis = str(row.get("prevalence_basis") or "")
    return f" · {basis}" if basis and row.get("absolute_risk_percent") is not None else ""


def _absolute_risk_label(
    user_pct: float | None,
    percentile: float | None,
    risk_ratio: float | None = None,
) -> str:
    """Short label for the visual risk context card."""
    if user_pct is None:
        return _percentile_badge_label(percentile)
    if user_pct < 2.0:
        if risk_ratio is not None and risk_ratio >= 1.5:
            return f"Low absolute risk ({risk_ratio:.1f}x average)"
        return "Low absolute risk"
    if user_pct < 5.0:
        return "Modest absolute risk"
    if user_pct < 10.0:
        return "Elevated absolute risk"
    return "High absolute risk"


def _percentile_method_tone(method_label: str) -> str:
    """Semantic tone for percentile source labels in the chart side panel."""
    if method_label == "1000G ref":
        return "good"
    if method_label in (
        "calculated", "calculated (scored variants)", "published mean/SD", "published quantiles",
    ):
        return "info"
    if method_label == "No calibration":
        return "warning"
    if method_label in ("Insufficient coverage", "Strict partial score"):
        return "warning"
    return "neutral"


def _format_percentile_spread(values: list[float]) -> str:
    """Format the range of available population percentiles."""
    if not values:
        return "N/A"
    if len(values) == 1:
        return f"{values[0]:.1f} pct"
    return f"{min(values):.1f}-{max(values):.1f} pct"


_SYNTHETIC_QUALITY_LINK_COLORS: dict[str, str] = {
    "High": "#2e7d32",
    "Normal": "#1565c0",
    "Moderate": "#e65100",
    "Low": "#c62828",
}


def _pgs_link_items(
    pgs_ids: list[str],
    quality_labels: dict[str, str] | None = None,
) -> str:
    """Return detail-panel link items for PGS Catalog score pages.

    When *quality_labels* is provided (pgs_id -> synthetic quality label),
    each link is colored according to the model's quality tier.
    """
    items: list[dict[str, str]] = []
    for pgs_id in pgs_ids:
        item: dict[str, str] = {
            "label": pgs_id,
            "url": f"https://www.pgscatalog.org/score/{pgs_id}/",
        }
        if quality_labels:
            label = quality_labels.get(pgs_id, "")
            color = _SYNTHETIC_QUALITY_LINK_COLORS.get(label, "")
            if color:
                item["color"] = color
        items.append(item)
    return json.dumps(items)


def _clean_metadata_text(value: Any) -> str:
    """Return a display-safe string for optional metadata values."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"none", "nan", "null"}:
        return ""
    return text


def _shorten_text(text: str, limit: int = 90) -> str:
    """Trim long publication titles for compact detail-panel labels."""
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def _publication_display_label(row: dict[str, Any]) -> str:
    """Build a compact source-study label from joined publication metadata."""
    citation = _clean_metadata_text(row.get("citation"))
    if citation and citation != "()":
        return citation
    title = _clean_metadata_text(row.get("publication_title"))
    if title:
        return _shorten_text(title)
    pgp_id = _clean_metadata_text(row.get("pgp_id"))
    if pgp_id:
        return pgp_id
    pmid = _clean_metadata_text(row.get("publication_pmid") or row.get("pmid"))
    if pmid:
        return f"PMID {pmid}"
    return "Publication metadata unavailable"


def _publication_detail_text(row: dict[str, Any]) -> str:
    """Return title/journal/date text for source-study metric cards."""
    title = _clean_metadata_text(row.get("publication_title"))
    journal = _clean_metadata_text(row.get("publication_journal"))
    date = _clean_metadata_text(row.get("publication_date"))
    parts = [part for part in (journal, date) if part]
    suffix = f" ({', '.join(parts)})" if parts else ""
    return f"{_shorten_text(title, 110)}{suffix}" if title else "Original study metadata from PGS Catalog."


def _publication_link_dicts(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return source-publication link objects for detail panels and AI prompts."""
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        label = _publication_display_label(row)
        pgp_id = _clean_metadata_text(row.get("pgp_id"))
        pmid = _clean_metadata_text(row.get("publication_pmid") or row.get("pmid"))
        doi = _clean_metadata_text(row.get("publication_doi") or row.get("doi"))

        if pgp_id:
            key = f"pgp:{pgp_id}"
            if key not in seen:
                items.append({
                    "label": label,
                    "url": f"https://www.pgscatalog.org/publication/{pgp_id}/",
                    "color": "#1565c0",
                })
                seen.add(key)
            continue

        if pmid:
            key = f"pmid:{pmid}"
            if key not in seen:
                items.append({
                    "label": f"{label} (PubMed)",
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "color": "#1565c0",
                })
                seen.add(key)
            continue

        if doi:
            key = f"doi:{doi}"
            if key not in seen:
                items.append({
                    "label": f"{label} (DOI)",
                    "url": f"https://doi.org/{doi}",
                    "color": "#1565c0",
                })
                seen.add(key)

    if not items:
        items.append({
            "label": "Publication metadata unavailable in local PGS Catalog cache",
            "url": "https://www.pgscatalog.org/",
            "color": "#757575",
        })
    return items


def _publication_link_items(rows: list[dict[str, Any]]) -> str:
    """Return source-publication links for detail panels."""
    return json.dumps(_publication_link_dicts(rows))


def _source_link_prompt_lines(
    rows: list[dict[str, Any]],
    pgs_ids: list[str],
    publication_links_json: str = "",
) -> list[str]:
    """Build source-link prompt lines for external LLM assistants."""
    lines = [
        "Source links to use if your environment can open web pages:",
    ]
    for pgs_id in pgs_ids[:8]:
        clean_id = _clean_metadata_text(pgs_id)
        if clean_id:
            lines.append(f"- PGS Catalog score {clean_id}: https://www.pgscatalog.org/score/{clean_id}/")

    pub_links = _publication_link_dicts(rows) if rows else []
    if not pub_links and publication_links_json:
        try:
            parsed = json.loads(publication_links_json)
            if isinstance(parsed, list):
                pub_links = [
                    item
                    for item in parsed
                    if isinstance(item, dict)
                    and _clean_metadata_text(item.get("label"))
                    and _clean_metadata_text(item.get("url"))
                ]
        except json.JSONDecodeError:
            pub_links = []

    for item in pub_links[:8]:
        label = _clean_metadata_text(item.get("label"))
        url = _clean_metadata_text(item.get("url"))
        if label and url and "Publication metadata unavailable" not in label:
            lines.append(f"- Source publication {label}: {url}")

    lines.append(
        "Please try to use the PGS Catalog page and source publication links for extra context. "
        "If you cannot access a link, say that clearly instead of inventing details."
    )
    return lines


def _match_rate_explanation(
    match_rate: float,
    variants_matched: Any,
    variants_total: Any,
    variants_observed: Any = 0,
    variants_assumed_hom_ref: Any = 0,
    variants_unscorable_absent: Any = 0,
    variants_no_call: Any = 0,
    genotype_input_mode: str = "",
) -> str:
    """Explain model coverage in citizen-science language."""
    observed = int(variants_observed or 0)
    assumed = int(variants_assumed_hom_ref or 0)
    unscorable = int(variants_unscorable_absent or 0)
    no_call = int(variants_no_call or 0)
    if genotype_input_mode == "variant_only" and (assumed or unscorable or no_call):
        coverage = (
            f"Scored {variants_matched} of {variants_total} model markers: "
            f"{observed} observed in the file"
            + (f", {assumed} inferred as homozygous-reference" if assumed else "")
            + (f", {unscorable} unavailable because the reference allele was unknown" if unscorable else "")
            + (f", {no_call} present but no-called" if no_call else "")
            + ". "
        )
    else:
        coverage = (
            f"Your file contained {variants_matched} of {variants_total} markers used by this PRS model. "
        )
    if match_rate < 10:
        return (
            coverage
            + "That is too little of the recipe to interpret; treat the percentile and risk estimate as unreliable."
        )
    if match_rate < 50:
        return (
            coverage
            + "This is partial coverage, so the score may move if you use a fuller VCF or more complete genotype source."
        )
    return coverage + "This is enough coverage for the result to be usable, though it is still not a diagnosis."


def _quality_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count model quality labels in a stable display order."""
    quality_order = ["High", "Moderate", "Low", "Very Low"]
    counts = {quality: 0 for quality in quality_order}
    for row in rows:
        label = str(row.get("quality_label", "")).strip()
        if label in counts:
            counts[label] += 1
    return counts


def _format_quality_distribution(counts: dict[str, int]) -> str:
    """Format quality counts without ambiguous one-letter abbreviations."""
    if sum(counts.values()) == 0:
        return "Quality labels unavailable"
    return ", ".join(
        f"{quality}: {counts.get(quality, 0)}"
        for quality in ["High", "Moderate", "Low", "Very Low"]
    )


def _quality_distribution_tone(counts: dict[str, int]) -> str:
    """Return the display tone for an aggregate model-quality distribution."""
    if counts.get("Very Low", 0) > 0 or counts.get("Low", 0) > 0:
        return "danger"
    if counts.get("Moderate", 0) > 0:
        return "warning"
    if counts.get("High", 0) > 0:
        return "good"
    return "neutral"


def _trait_segment_card(
    label: str,
    rows: list[dict[str, Any]],
    pct_by_id: dict[str, float],
    tone: str,
) -> dict[str, Any]:
    """Build one summary card for a trait-level model segment."""
    if not rows:
        return {
            "label": label,
            "value": "N/A",
            "tone": "neutral",
            "subtext": "No models in this segment.",
        }
    values = list(pct_by_id.values())
    median_pct = _median(values)
    if median_pct is None:
        value = "N/A"
        range_text = "no percentile values"
    else:
        value = f"Median {median_pct:.1f}"
        range_text = f"range {min(values):.1f}-{max(values):.1f}"
    quality_text = _format_quality_distribution(_quality_distribution(rows))
    return {
        "label": label,
        "value": value,
        "tone": tone,
        "subtext": f"{len(rows)} model(s); {range_text}; {quality_text}",
    }


def _normalize_genotypes_lf(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Return a copy of *lf* with polars-bio interval columns mapped to VCF convention.

    ``start`` -> ``pos`` (if ``pos`` is absent) and ``end`` is dropped.
    The original LazyFrame is never mutated.
    """
    cols = lf.collect_schema().names()
    if "pos" not in cols and "start" in cols:
        lf = lf.rename({"start": "pos"})
        cols = lf.collect_schema().names()
    if "end" in cols:
        lf = lf.drop("end")
    return lf


def _svg_asset_data_uri(filename: str) -> str:
    """Return a data URI for a prs-ui SVG asset bundled with the package."""
    package_asset = Path(__file__).resolve().parent / "assets" / filename
    source_asset = Path(__file__).resolve().parents[1] / "assets" / filename
    asset_path = package_asset if package_asset.exists() else source_asset
    if not asset_path.exists():
        return f"/{filename}"
    svg_text = asset_path.read_text(encoding="utf-8")
    return f"data:image/svg+xml;utf8,{urllib.parse.quote(svg_text, safe='')}"


_AI_ASSISTANTS: list[dict[str, str]] = [
    {
        "name": "ChatGPT", "base_url": "https://chatgpt.com/?q=",
        "color": "#10A37F", "iconUrl": _svg_asset_data_uri("openai.svg"),
        "limit_env": "PRS_AI_CHATGPT_MAX_CHARS", "default_limit": "3000",
    },
    {
        "name": "Claude", "base_url": "https://claude.ai/new?q=",
        "color": "#DA7756", "iconUrl": _svg_asset_data_uri("claude.svg"),
        "limit_env": "PRS_AI_CLAUDE_MAX_CHARS", "default_limit": "6000",
    },
    {
        "name": "Perplexity", "base_url": "https://www.perplexity.ai/search?q=",
        "color": "#21808D", "iconUrl": _svg_asset_data_uri("perplexity.svg"),
        "limit_env": "PRS_AI_PERPLEXITY_MAX_CHARS", "default_limit": "3000",
    },
    {
        "name": "Grok", "base_url": "https://grok.com/?q=",
        "color": "#1D1D1F", "iconUrl": _svg_asset_data_uri("grok.svg"),
        "limit_env": "PRS_AI_GROK_MAX_CHARS", "default_limit": "3000",
    },
]


def _safe_download_stem(label: str) -> str:
    """Filesystem-safe lowercase stem for a chart download filename."""
    cleaned = "".join(
        ch.lower() if ch.isalnum() else "_"
        for ch in (label or "").strip()
    )
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")[:80] or "prs"


CONTRIBUTION_TOP_N_CHOICES: list[str] = ["100", "500", "2000", "All"]


def contribution_top_n_choice(n: int) -> str:
    """Select-box label for the extract-only top-N control."""
    return "All" if int(n) <= 0 else str(int(n))


def parse_contribution_top_n(value: str | int | list[str]) -> int:
    """Parse the extract-only top-N control. ``0`` / ``All`` means no cap."""
    if isinstance(value, list):
        value = value[0] if value else 500
    if value in ("All", "all", "", None):
        return 0
    return int(value)


def extract_top_n_or_none(n: int) -> int | None:
    """UI ``0`` (All) becomes ``None`` for ``extract_prs_contributions``."""
    return None if n is None or int(n) <= 0 else int(n)


def contributions_download_stem(pgs_id: str, sample: str, top_n: int) -> str:
    """Filename stem for a per-variant extract (not the PRS score CSV)."""
    parts = [_safe_download_stem(pgs_id)]
    if sample:
        parts.append(_safe_download_stem(sample))
    parts.append("all" if int(top_n) <= 0 else f"top{int(top_n)}")
    parts.append("contributions")
    return "_".join(parts)


def resolve_extract_pgs_id(selected_result_id: str, selected_pgs_ids: list[str]) -> str:
    """PGS ID for extract: clicked result first, else the catalog selection."""
    if selected_result_id:
        return selected_result_id
    if selected_pgs_ids:
        return selected_pgs_ids[0]
    return ""


def _genome_file_label(path: str | None) -> str:
    """Return a concise label for the genotype source used in AI prompts."""
    if not path:
        return ""
    name = Path(path).name
    for suffix in (".normalized.parquet", ".parquet"):
        if name.endswith(suffix):
            return name[: -len(suffix)] or name
    return name


def _trait_heritability_summary(
    rows: list[dict[str, Any]],
    selected_ancestry: str = "EUR",
    restrict_to_selected: bool = True,
    sample_ancestries: list[str] | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Summarize distinct h2 estimates across a trait group.

    Defaults to the selected (detected) population so European does not still
    list Combined / African / …. Pass *sample_ancestries* to include every
    superpopulation actually present in the loaded genomes.
    """
    return summarize_heritability(
        rows,
        selected_ancestry=selected_ancestry,
        restrict_to_selected=restrict_to_selected,
        sample_ancestries=sample_ancestries,
    )


def _get_char_limit(assistant: dict[str, str]) -> int:
    return int(os.environ.get(assistant["limit_env"], assistant["default_limit"]))


def _build_ai_links(prompt_kind: Literal["score", "trait_summary"], row: dict[str, Any]) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for assistant in _AI_ASSISTANTS:
        limit = _get_char_limit(assistant)
        prompt = build_prs_ai_prompt(prompt_kind, row=row, limit=limit)
        encoded = urllib.parse.quote(prompt, safe="")
        url = assistant["base_url"] + encoded
        link: dict[str, Any] = {
            "label": f"Ask {assistant['name']}",
            "url": url,
            "copyText": "",
            "color": assistant["color"],
            "title": f"Open {assistant['name']} with a ready-made prompt",
        }
        if assistant.get("iconUrl"):
            link["iconUrl"] = assistant["iconUrl"]
        links.append(link)
    other_limit = int(os.environ.get("PRS_AI_OTHER_MAX_CHARS", "6000"))
    other_prompt = build_prs_ai_prompt(prompt_kind, row=row, limit=other_limit)
    links.append({
        "label": "Other LLMs ⓘ",
        "url": "",
        "copyText": other_prompt,
        "color": "#5f6368",
        "title": (
            "Copy the prompt, then paste it into Gemini or another LLM manually. "
            "Some assistants do not support reliable prompt-prefill URLs."
        ),
    })
    return links


def _parse_ai_ask(raw: Any) -> list[dict[str, Any]]:
    """Decode the JSON ``ai_ask`` payload stored on a result row."""
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, str) and raw.startswith("["):
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    return []


def ai_links_for_selection(
    view_mode: str,
    selected_id: str,
    prs_rows: list[dict[str, Any]],
    trait_rows: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Ask-AI buttons for the current (or first) result row.

    Used above the results table so people can ask before scrolling a
    number-heavy grid. ``view_mode`` is ``grouped`` (trait) or individual.
    """
    grouped = view_mode == "grouped"
    rows = trait_rows if grouped else prs_rows
    key = "trait" if grouped else "pgs_id"
    chosen: dict[str, Any] | None = None
    if selected_id:
        for row in rows:
            if str(row.get(key) or "") == selected_id:
                chosen = row
                break
    if chosen is None and rows:
        chosen = rows[0]
    if chosen is None:
        return []
    links: list[dict[str, str]] = []
    for item in _parse_ai_ask(chosen.get("ai_ask")):
        links.append({
            "label": str(item.get("label") or "Ask AI"),
            "url": str(item.get("url") or ""),
            "copyText": str(item.get("copyText") or ""),
            "color": str(item.get("color") or "#5f6368"),
            "title": str(item.get("title") or ""),
        })
    return links


def loaded_grid_selection_model(
    rows: list[dict[str, Any]],
    selected_keys: Iterable[str],
    key_field: str,
) -> dict[str, Any]:
    """Build a MUI ``include`` selection model for the currently-loaded rows.

    A row is included when its ``key_field`` value is in ``selected_keys``.
    The MUI selection model is keyed by the positional ``__row_id__`` that the
    server-side grid renumbers on every sort/filter, so the model must be
    re-derived from the durable selection (``selected_keys``) every time the
    loaded rows change -- otherwise stale positional ids point at the wrong
    rows under the new ordering.
    """
    selected = {str(k) for k in selected_keys}
    ids = [
        int(row["__row_id__"])
        for row in rows
        if row.get("__row_id__") is not None and str(row.get(key_field)) in selected
    ]
    return {"type": "include", "ids": ids}


VISITOR_TABLE_MARK = "#visitor-"
MAX_VISITOR_TABLES = 2000


def set_visitor_lazyframe(self: Any, lf: pl.LazyFrame, **kwargs: Any) -> Any:
    """``LazyFrameGridMixin.set_lazyframe``, with a table of the visitor's own.

    reflex-mui-datagrid (0.3.14) files the table under the state's class name, one for
    the whole server: the next visitor's table replaced it, and a scroll or sort then
    showed this visitor the other one's rows, their genome included. The table is moved
    to an id only this state holds. Use it as ``set_lazyframe`` in every grid state.

    The oldest tables go once ``MAX_VISITOR_TABLES`` are held. Their visitors get no
    new rows until they load the grid again. Pass scans or shared frames, not copies.
    """
    shared = type(self).__name__
    own = self._lf_grid_cache_id
    if VISITOR_TABLE_MARK not in own:
        own = f"{shared}{VISITOR_TABLE_MARK}{uuid4().hex}"
    try:
        yield from LazyFrameGridMixin.set_lazyframe(self, lf, **kwargs)
    finally:
        table = _cache_registry.pop(shared, None)
        _cache_registry.pop(own, None)
        if table is not None:
            _cache_registry[own] = table
        self._lf_grid_cache_id = own
        held = [key for key in _cache_registry if VISITOR_TABLE_MARK in key]
        for key in held[: max(0, len(held) - MAX_VISITOR_TABLES)]:
            del _cache_registry[key]


def with_tie_breakers(sort_model: list[dict[str, Any]], *fields: str) -> list[dict[str, Any]]:
    """Add last sort keys, so that tied rows keep one order from page to page.

    Every scrolled page sorts anew. Without this, tied rows change places between pages
    and some are shown twice while others never appear.
    """
    used = {item.get("field") for item in sort_model}
    return [*sort_model, *({"field": f, "sort": "asc"} for f in fields if f not in used)] if sort_model else sort_model


def first_fields(state: Any, n: int = 4) -> list[str]:
    """Leading columns of the loaded table: tie breakers where no single column is unique."""
    return [str(column["field"]) for column in state.lf_grid_columns[:n]]


def header_checkbox_click(
    rows: list[dict[str, Any]], selection: list[str], model: dict[str, Any], key_field: str, row_count: int,
) -> str | None:
    """``"all"`` or ``"none"`` when a selection event is the header checkbox, else None.

    The header stands for every match, loaded or not. MUI reports its tick as "exclude
    nothing", or under a column filter as all loaded rows, and its untick as no rows.
    A single click changes one row, so a change of several at once is the header.
    """
    ids = {int(i) for i in model.get("ids", [])}
    if model.get("type", "include") == "exclude":
        return None if ids else "all"
    chosen = set(selection)
    ticked = sum(str(row.get(key_field)) in chosen for row in rows)
    if not ids:
        return "none" if ticked > 1 else None
    whole_page = row_count > len(rows) and ids >= {int(row["__row_id__"]) for row in rows}
    return "all" if whole_page and len(rows) - ticked > 1 else None


def merge_loaded_grid_selection(
    rows: list[dict[str, Any]],
    current_selection: list[str],
    model: dict[str, Any],
    key_field: str,
) -> list[str]:
    """Merge a MUI selection-model change into a durable selection list.

    Only rows currently loaded in the grid are *in scope* of the event; keys
    selected outside the loaded scope (off-page, or filtered out under a
    different filter) are preserved so changing the sort/filter never drops
    them.  Returns the new ordered, de-duplicated selection.

    The ``{type: "exclude", ids: []}`` "select all" case is **not** handled
    here (the full filtered set is not derivable from the loaded rows alone);
    callers must special-case it.
    """
    selection_type: str = model.get("type", "include")
    selected_row_ids: set[int] = {int(i) for i in model.get("ids", [])}

    loaded_scope: set[str] = set()
    within_scope: list[str] = []
    for row in rows:
        raw = row.get(key_field)
        if not raw:
            continue
        key = str(raw)
        loaded_scope.add(key)
        row_id = row.get("__row_id__")
        in_set = (int(row_id) in selected_row_ids) if row_id is not None else False
        if (selection_type == "include" and in_set) or (
            selection_type == "exclude" and not in_set
        ):
            within_scope.append(key)

    preserved = [k for k in current_selection if k not in loaded_scope]
    return list(dict.fromkeys([*preserved, *within_scope]))


def _detected_sample_ancestries(samples: list[dict]) -> list[str]:
    """Distinct 1000G superpopulations inferred for loaded samples."""
    codes: list[str] = []
    seen: set[str] = set()
    for sample in samples:
        code = str(sample.get("ancestry") or "").upper()
        if code not in SUPERPOPULATIONS or code in seen:
            continue
        seen.add(code)
        codes.append(code)
    return codes


def _sample_ancestry_for_row(row: dict[str, Any], samples: list[dict], selected_ancestry: str) -> str:
    """Detected superpopulation for this result row's sample, else the majority."""
    label = str(row.get("sample") or "")
    if label:
        for sample in samples:
            if str(sample.get("label") or "") != label:
                continue
            code = str(sample.get("ancestry") or "").upper()
            if code in SUPERPOPULATIONS:
                return code
            break
    return selected_ancestry


def _sample_color_map(samples: list[dict]) -> dict[str, str]:
    """``{label: color}`` from the sample registry (CLI palette order)."""
    return {
        str(s.get("label") or ""): str(s.get("color") or sample_color(i))
        for i, s in enumerate(samples)
    }


def _build_trait_summary_columns() -> list[dict]:
    """Build column definitions for the trait-level summary grid."""
    from reflex_mui_datagrid.models import ColumnDef

    _SIGNAL_COLORS: dict[str, str] = {
        "Consistently elevated": "#c62828",
        "Elevated in some models": "#e65100",
        "Mixed": "#f57f17",
        "Possible outlier": "#6a1b9a",
        "Only one model": "#757575",
        "Mostly average": "#2e7d32",
        "Consistently high (favourable)": "#2e7d32",
        "High in some models (favourable)": "#2e7d32",
        "Consistently high": "#1565c0",
        "High in some models": "#1565c0",
    }
    _SIGNAL_BG: dict[str, str] = {
        "Consistently elevated": "#ffebee",
        "Elevated in some models": "#fff3e0",
        "Mixed": "#fffde7",
        "Possible outlier": "#f3e5f5",
        "Only one model": "#f5f5f5",
        "Mostly average": "#e8f5e9",
        "Consistently high (favourable)": "#e8f5e9",
        "High in some models (favourable)": "#e8f5e9",
        "Consistently high": "#e3f2fd",
        "High in some models": "#e3f2fd",
    }
    _CONSISTENCY_COLORS: dict[str, str] = {
        "Consistent": "#2e7d32",
        "Some variation": "#f57f17",
        "Wide spread": "#c62828",
        "Possible outlier": "#6a1b9a",
        "Only one model": "#757575",
    }
    _CONSISTENCY_BG: dict[str, str] = {
        "Consistent": "#e8f5e9",
        "Some variation": "#fff3e0",
        "Wide spread": "#ffebee",
        "Possible outlier": "#f3e5f5",
        "Only one model": "#f5f5f5",
    }
    _QUALITY_COLORS: dict[str, str] = {
        "High": "#2e7d32",
        "Normal": "#1565c0",
        "Moderate": "#f57f17",
        "Low": "#c62828",
        "Very Low": "#c62828",
        "N/A": "#757575",
    }
    _QUALITY_BG: dict[str, str] = {
        "High": "#e8f5e9",
        "Normal": "#e3f2fd",
        "Moderate": "#fff3e0",
        "Low": "#ffebee",
        "Very Low": "#ffebee",
        "N/A": "#f5f5f5",
    }

    _RELIABILITY_COLORS: dict[str, str] = {
        "Reliable": "#2e7d32",
        "Partial match": "#f57f17",
        "⚠ UNRELIABLE": "#ffffff",
        "No percentile": "#757575",
    }
    _RELIABILITY_BG: dict[str, str] = {
        "Reliable": "#e8f5e9",
        "Partial match": "#fff3e0",
        "⚠ UNRELIABLE": "#c62828",
        "No percentile": "#f5f5f5",
    }

    columns = [
        ColumnDef(field="trait", header_name="Trait", min_width=180, flex=1),
        ColumnDef(
            field="higher_percentile_means",
            header_name="Higher percentile means",
            min_width=220,
            flex=1,
            description=(
                "The curated concept axis the percentiles are aligned to. Models that "
                "point the other way are flipped; models in curation review or without a "
                "curated direction are listed but not counted."
            ),
        ),
        ColumnDef(
            field="not_counted", header_name="Not counted", type="number", min_width=110,
            description="Models listed in the group but left out of its numbers (in review, uncurated, or another concept).",
        ),
        ColumnDef(
            field="reported_traits",
            header_name="Reported Trait",
            min_width=280,
            flex=2,
            description=(
                "PGS Catalog reported phenotype(s). Several reported outcomes "
                "can share one mapped ontology term."
            ),
        ),
        ColumnDef(field="trait_efo_id", header_name="EFO ID", min_width=140),
        ColumnDef(
            field="heritability",
            header_name="Heritability (h²)",
            min_width=260,
            description=(
                "Population-level heritability: the fraction of trait variation "
                "statistically associated with genetic differences in a studied population."
            ),
        ),
        ColumnDef(
            field="reliability", header_name="Data Reliability", min_width=160,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": _RELIABILITY_COLORS,
                "bgColorMap": _RELIABILITY_BG,
            },
        ),
        ColumnDef(
            field="overall_signal", header_name="Signal", min_width=170,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": _SIGNAL_COLORS,
                "bgColorMap": _SIGNAL_BG,
            },
        ),
        ColumnDef(
            field="best_model_pctl", header_name="Percentile (most reliable model)", type="number", min_width=200,
            description="Percentile from the highest-quality model with usable model coverage (≥50%) — quality ranking, not best outcome",
            cell_renderer_type="progress_bar",
            cell_renderer_config={
                "color": "#5b5bd6", "trackColor": "#e0e0e0", "showValue": True,
            },
        ),
        ColumnDef(
            field="typical_percentile", header_name="Median Pctl (usable models)", type="number", min_width=200,
            description="Median percentile across models with model coverage ≥50% only",
            cell_renderer_type="progress_bar",
            cell_renderer_config={
                "color": "#7c7cc9", "trackColor": "#e0e0e0", "showValue": True,
            },
        ),
        ColumnDef(
            field="highest_percentile", header_name="Highest Pctl.", type="number", min_width=140,
            cell_renderer_type="progress_bar",
            cell_renderer_config={
                "color": "#c62828", "trackColor": "#ffcdd2", "showValue": True,
            },
        ),
        ColumnDef(field="best_absolute_risk", header_name="Abs. Risk (median)", min_width=170),
        ColumnDef(field="risk_vs_average", header_name="vs Average", min_width=110),
        ColumnDef(field="n_models", header_name="Models", type="number", min_width=90),
        ColumnDef(field="usable_models", header_name="Usable Models", type="number", min_width=130,
                  description="Models with model coverage ≥50%"),
        ColumnDef(field="high_confidence_models", header_name="High Quality Models", type="number", min_width=150),
        ColumnDef(field="high_confidence_median", header_name="High Quality Median", min_width=160),
        ColumnDef(field="percentile_range", header_name="Pctl. Range", min_width=110),
        ColumnDef(
            field="consistency", header_name="Consistency", min_width=140,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": _CONSISTENCY_COLORS,
                "bgColorMap": _CONSISTENCY_BG,
            },
        ),
        ColumnDef(
            field="best_quality", header_name="Best Quality", min_width=120,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": _QUALITY_COLORS,
                "bgColorMap": _QUALITY_BG,
            },
        ),
        ColumnDef(field="best_metric", header_name="Best Metric", min_width=150),
        ColumnDef(
            field="best_match_rate", header_name="Best Coverage", type="number", min_width=130,
            cell_renderer_type="progress_bar",
            cell_renderer_config={
                "color": "#43a047", "trackColor": "#e8e8e8", "showValue": True,
            },
        ),
        ColumnDef(field="outlier_ids", header_name="Outlier IDs", min_width=140),
        ColumnDef(field="pgs_ids", header_name="PGS IDs", min_width=220),
    ]
    return [column.dict() for column in columns]


def _set_container_width(spec: dict) -> dict:
    """Patch a Vega-Lite spec to use responsive container width."""
    spec["width"] = "container"
    if "vconcat" in spec:
        for sub in spec["vconcat"]:
            sub["width"] = "container"
    if "hconcat" in spec:
        for sub in spec["hconcat"]:
            sub["width"] = "container"
    return spec


def _generate_default_spec() -> dict:
    """Placeholder bell curve spec shown when no result is selected."""
    import altair as alt

    curve = _std_bell_curve_data(n_points=150)
    source = alt.Data(values=curve)
    area = (
        alt.Chart(source)
        .mark_area(opacity=0.15, color="#455A64")
        .encode(
            x=alt.X("z_score:Q", title="Z-Score"),
            y=alt.Y("density:Q", title="Density"),
        )
    )
    line = (
        alt.Chart(source)
        .mark_line(color="#455A64", strokeWidth=1.5, opacity=0.5)
        .encode(x="z_score:Q", y="density:Q")
    )
    label = (
        alt.Chart(alt.Data(values=[{"z_score": 0, "density": 0.42, "text": "Select a result to view its distribution"}]))
        .mark_text(fontSize=14, color="#999")
        .encode(x="z_score:Q", y="density:Q", text="text:N")
    )
    chart = (
        alt.layer(area, line, label)
        .properties(width="container", height=300, title="PRS Distribution")
        .configure_axis(grid=False)
        .configure_view(strokeWidth=0)
    )
    return chart.to_dict()


def _empty_trait_chart_payload() -> dict[str, Any]:
    return {
        "spec": _generate_default_spec(),
        "html": "",
        "height": "900px",
    }


def _trait_row_for_display(summary_rows: list[dict], trait_display: str) -> dict[str, Any] | None:
    """Find the current trait-summary row for a concise or raw trait label."""
    wanted = _concise_trait_label(trait_display)
    for tr in summary_rows:
        row_trait = str(tr.get("trait") or "")
        if row_trait == trait_display or _concise_trait_label(row_trait) == wanted:
            return tr
    return None


def _trait_result_info(trait: str, trait_row: dict[str, Any] | None) -> dict[str, Any]:
    info: dict[str, Any] = {"trait": trait}
    if not trait_row:
        return info
    info.update({
        "n_models": trait_row.get("n_scoped", trait_row.get("n_models")),
        "typical_percentile": trait_row.get("typical_percentile"),
        "best_model_pctl": trait_row.get("best_model_pctl"),
        "best_pgs_id": trait_row.get("best_pgs_id"),
        "reliability": trait_row.get("reliability"),
        "overall_signal": trait_row.get("overall_signal"),
        "best_absolute_risk": trait_row.get("best_absolute_risk"),
        "population_average": trait_row.get("population_average"),
        "scope_label": trait_row.get("scope_label"),
    })
    return info


def _chart_distributions(catalog: PRSCatalog) -> pl.DataFrame | None:
    """Share only public reference data across renders of the same catalog."""
    try:
        return catalog._cached(
            ("ui_distributions",), lambda: catalog.reference_distributions(panel="1000g", allow_network=False).collect()
        )
    except Exception:
        return None


def _render_trait_chart(
    trait_display: str,
    trait_row: dict[str, Any] | None,
    results: list[dict],
    *,
    catalog: PRSCatalog,
    ancestry: str,
    percentile_source: str,
    model_scope: str,
    multi: bool,
    genotypes_path: str,
) -> dict[str, Any]:
    """Render the same report for an initial selection and a later row click."""
    dist_df = _chart_distributions(catalog)
    if dist_df is None or dist_df.height == 0:
        return _empty_trait_chart_payload()

    pgs_ids: set[str] = set()
    if trait_row and trait_row.get("pgs_ids"):
        pgs_ids = {pid.strip() for pid in str(trait_row["pgs_ids"]).split(",") if pid.strip()}

    user_results = [
        r for r in results
        if r.get("pgs_id") in pgs_ids and r.get("score") is not None
    ] if pgs_ids else [
        r for r in results
        if r.get("score") is not None
    ]
    chart_user_results = []
    for row in user_results:
        chart_row = dict(row)
        absolute_risk_percent = row.get("absolute_risk_percent")
        population_average_percent = row.get("population_average_percent")
        chart_row["absolute_risk"] = (
            float(absolute_risk_percent) / 100.0
            if isinstance(absolute_risk_percent, int | float)
            else row.get("absolute_risk")
        )
        chart_row["population_prevalence"] = (
            float(population_average_percent) / 100.0
            if isinstance(population_average_percent, int | float)
            else None
        )
        chart_row["risk_ratio"] = (
            float(row["risk_ratio_value"])
            if isinstance(row.get("risk_ratio_value"), int | float)
            else None
        )
        pct, _panel = resolve_row_percentile(
            chart_row,
            percentile_source=percentile_source,
            selected_ancestry=ancestry,
        )
        if pct is not None:
            chart_row["percentile"] = pct
        if percentile_source == "selected":
            chart_row.pop("z_score", None)
        chart_row = refresh_row_absolute_risk(
            chart_row,
            catalog,
            allow_network=False,
            percentile_source=percentile_source,
            selected_ancestry=ancestry,
        )
        chart_user_results.append(chart_row)

    # Multi-sample: group per-sample rows CLI-style ({label: rows}), keep
    # the first sample's rows as the primary ``user_results`` list.  The
    # report deliberately gets no ``sample_files`` legend table — the UI
    # already shows every sample (with build + ancestry) in the source
    # rows above, so the embedded report would only duplicate them.
    multi_results: dict[str, list[dict]] | None = None
    report_sample_name = _genome_file_label(genotypes_path)
    if multi:
        grouped = {
            label: rows
            for label, rows in _group_rows_by_sample(chart_user_results).items()
            if label
        }
        if len(grouped) > 1:
            multi_results = grouped
            chart_user_results = grouped[next(iter(grouped))]
            report_sample_name = ", ".join(grouped)

    display_trait = _concise_trait_label(str(trait_row.get("trait") or trait_display)) if trait_row else _concise_trait_label(trait_display)
    search_trait = user_results[0].get("trait", "") if user_results else display_trait
    n_chart_models = len(
        {str(r.get("pgs_id") or "") for r in chart_user_results}
    )
    chart_title = (
        f"{display_trait} — {n_chart_models} models"
        if chart_user_results else display_trait
    )
    if pgs_ids:
        dist_df = dist_df.filter(pl.col("pgs_id").is_in(list(pgs_ids)))

    try:
        chart = plot_trait_scores(
            search_trait,
            dist_df,
            user_results=chart_user_results,
            ancestry=ancestry,
            ancestries=["AFR", "AMR", "EAS", "EUR", "SAS"],
            default_visible_ancestries=[ancestry],
            title=chart_title,
            width=560,
            height=300,
            show_table=False,
            max_scores=max(25, n_chart_models),
            model_scope=model_scope,
            percentile_source=percentile_source,
            multi_user_results=multi_results,
            pgs_ids=sorted(pgs_ids) if pgs_ids else None,
        )
        html = trait_report_html(
            chart,
            display_trait,
            chart_user_results,
            ancestry,
            sample_name=report_sample_name,
            model_scope=model_scope,
            percentile_source=percentile_source,
            multi_user_results=multi_results,
        )
        # Bandaid for the residual "jumping height": estimate the report
        # height from the model count (stat cards + chart + AI buttons ≈
        # 900px base, then ~3 median rows + one row per model at ~40px) so
        # the iframe mounts near its final size.  Capped so a huge trait
        # group doesn't produce an absurd frame; postMessage trims the rest.
        n_samples = len(multi_results) if multi_results else 1
        height = f"{min(900 + (n_chart_models + 3 + n_samples * 2) * 40, 4200)}px"
        return {
            "spec": _set_container_width(chart.to_dict()),
            "html": html,
            "height": height,
        }
    except Exception:
        import traceback
        traceback.print_exc()
        return _empty_trait_chart_payload()


def build_trait_summary_rows(
    results: list[dict[str, Any]],
    group_by: str = TRAIT_GROUP_BY_CONCEPT,
    model_scope: str = "high_moderate",
    ancestry: str = "EUR",
    percentile_source: str = "native",
    *,
    samples: list[dict] | None = None,
    sample_colors: dict[str, str] | None = None,
    genotypes_path: str = "",
    view_mode: str = "grouped",
    selected_result_id: str = "",
    catalog: PRSCatalog | None = None,
    large_chart_threshold: int = 4,
    large_chart_height: int = 400,
    large_chart_max_width: int = 1800,
) -> tuple[list[dict], list[dict], dict[str, dict[str, Any]]]:
    """Build summary rows, column definitions and the initially visible report.

    Pass plain result and sample snapshots. In grouped mode the chart mapping
    contains the retained or first trait ID and its spec, HTML, height and info.
    Other reports stay lazy. An empty summary or individual mode has no chart.
    """
    columns = _build_trait_summary_columns()
    if not results:
        return [], columns, {}
    catalog = _catalog if catalog is None else catalog
    samples = samples or []
    sample_ancestries = _detected_sample_ancestries(samples)
    if sample_colors is None:
        sample_colors = _sample_color_map(samples)
    multi = len(samples) > 1
    genome_file = (
        ", ".join(str(s.get("label") or "") for s in samples)
        if multi else _genome_file_label(genotypes_path)
    )

    def summarize(group: list[dict[str, Any]]) -> TraitSummaryStats:
        return summarize_trait_rows(
            group,
            model_scope=model_scope,
            selected_ancestry=ancestry,
            percentile_source=percentile_source,
            sample_ancestries=sample_ancestries,
        )

    summary_rows: list[dict[str, Any]] = []
    for index, rows in enumerate(_group_prs_rows_by_trait(results, group_by)):
        rows.sort(key=lambda r: float(r.get("synthetic_quality") or 0), reverse=True)

        trait, reported_traits = _trait_group_display_label(
            rows, group_by
        )
        efo_id = str(rows[0].get("trait_efo_id") or "")
        pgs_ids = list(dict.fromkeys(
            str(row.get("pgs_id", "")) for row in rows if row.get("pgs_id")
        ))
        refreshed_rows = [
            refresh_row_absolute_risk(
                row,
                catalog,
                allow_network=False,
                percentile_source=percentile_source,
                selected_ancestry=ancestry,
            )
            for row in rows
        ]
        # In a comparison, the first sample supplies the headline.
        # A pooled summary would just be discarded.
        sample_stats: dict[str, TraitSummaryStats] = {}
        if multi:
            by_sample = _group_rows_by_sample(refreshed_rows)
            by_sample.pop("", None)
            if len(by_sample) > 1:
                sample_stats = {label: summarize(group) for label, group in by_sample.items()}
        stats = next(iter(sample_stats.values())) if sample_stats else summarize(refreshed_rows)
        confidence_segments = [
            _trait_segment_card(
                f"Median (selected) — {stats.scope_label}",
                stats.scoped_rows,
                stats.pct_by_id,
                "good" if stats.n_scoped > 0 else "danger",
            ),
        ]

        scoped_rows = stats.scoped_rows
        pct_by_id = stats.pct_by_id
        median_pct = stats.median_pct
        mean_pct = stats.mean_pct
        std_pct = stats.std_pct
        min_pct = stats.min_pct
        max_pct = stats.max_pct
        spread = stats.spread
        outliers = stats.outliers
        outlier_detail = stats.outlier_detail
        overall_signal = curated_trait_signal(
            stats.overall_signal, stats.axis_aligned, stats.curated_valence
        )
        n_usable = stats.n_usable
        reliability = stats.reliability
        high_confidence_rows = stats.high_quality_rows
        high_confidence_median = stats.high_quality_median
        best_usable_row = stats.best_row
        best_model_pctl = stats.best_model_pctl
        best_row = stats.best_row or {}
        worst_row = stats.worst_row or best_row
        best_risk = stats.absolute_risk
        best_pgs_id = str(best_row.get("pgs_id", ""))
        heritability = stats.heritability_text
        heritability_detail = stats.heritability_detail
        heritability_metrics = stats.heritability_metrics
        best_quality = str(best_row.get("synthetic_quality_label", "")) or "N/A"
        best_user_pct = stats.user_risk_pct
        pop_avg_pct = stats.pop_avg_pct
        risk_vs_average = stats.risk_vs_average
        consistency = stats.consistency

        # Percentile spread chart: each PRS model as a data point
        # Shape = quality tier (star/pentagon/square/triangle-down)
        # Fill = range status: filled+green = in range with good match,
        # dot+grey = extreme or low match, open+red = outlier.
        sq_label_by_id: dict[str, str] = {
            str(row.get("pgs_id", "")): str(row.get("synthetic_quality_label") or "")
            for row in rows
        }
        row_by_id: dict[str, dict[str, Any]] = {
            str(row.get("pgs_id", "")): row
            for row in rows
            if row.get("pgs_id")
        }
        model_items: list[dict[str, Any]] = []
        model_outlier_labels: list[str] = []
        if sample_stats:
            # Comparison mode: per-sample median diamonds + per-model dots,
            # all colored by sample (CLI look).  Quality still drives the
            # marker shape.
            for s_index, (s_label, s_stats) in enumerate(sample_stats.items()):
                s_color = sample_colors.get(s_label, sample_color(s_index))
                sample_outliers = set(s_stats.outliers)
                if s_stats.median_pct is not None:
                    model_items.append({
                        "label": f"{s_label} median",
                        "value": round(s_stats.median_pct, 1),
                        "symbol": "diamond",
                        "markerSize": 13,
                        "markerColor": s_color,
                    })
                for s_pgs_id, s_pct in sorted(
                    s_stats.pct_by_id.items(), key=lambda item: item[1], reverse=True
                ):
                    base_shape = _quality_marker_shape(sq_label_by_id.get(s_pgs_id, ""))
                    item_label = f"{s_pgs_id} · {s_label}"
                    model_items.append({
                        "label": item_label,
                        "value": s_pct,
                        "symbol": (
                            f"{base_shape}-open"
                            if s_pgs_id in sample_outliers
                            else base_shape
                        ),
                        "markerColor": s_color,
                    })
                    if s_pgs_id in sample_outliers:
                        model_outlier_labels.append(item_label)
        else:
            outlier_ids = set(outliers)
            for pgs_id, pct in sorted(pct_by_id.items(), key=lambda item: item[1], reverse=True):
                is_outlier = pgs_id in outlier_ids
                quality_label = sq_label_by_id.get(pgs_id, "")
                base_shape = _quality_marker_shape(quality_label)
                match_rate_val = float(row_by_id.get(pgs_id, {}).get("match_rate") or 100.0)
                symbol, marker_color = _bell_curve_marker(base_shape, pct, is_outlier, match_rate_val)
                panel = stats.panel_by_id.get(pgs_id, "")
                model_items.append({
                    "label": f"{pgs_id} ({panel})" if panel else pgs_id,
                    "value": pct,
                    "symbol": symbol,
                    "markerColor": marker_color,
                })
                if is_outlier:
                    model_outlier_labels.append(pgs_id)

        match_rate_items: list[dict[str, Any]] = []
        for row in sorted(scoped_rows or rows, key=lambda item: float(item.get("match_rate") or 0.0), reverse=True):
            pgs_id = str(row.get("pgs_id", ""))
            if not pgs_id:
                continue
            match_rate_pct = float(row.get("match_rate") or 0.0)  # already 0-100 scale
            sq_label = str(row.get("synthetic_quality_label") or "N/A")
            tier_metric = str(row.get("quality_tier_metric") or "No metric")
            row_sample = _result_sample(row)
            item_label = (
                f"{pgs_id} · {row_sample} ({sq_label})"
                if sample_stats and row_sample
                else f"{pgs_id} ({sq_label})"
            )
            match_rate_items.append({
                "label": item_label,
                "value": f"{match_rate_pct:.1f}%",
                "tone": _match_rate_tone(match_rate_pct),
                "subtext": tier_metric,
            })

        sample_median_texts = [
            f"{s_label} {s_stats.median_pct:.0f}"
            for s_label, s_stats in sample_stats.items()
            if s_stats.median_pct is not None
        ]
        percentile_chart: dict[str, Any] = {
            "score": None if sample_stats else median_pct,
            "scoreLabel": (
                f"Medians — {' · '.join(sample_median_texts)}"
                if sample_stats and sample_median_texts
                else f"Median: {format_percentile_with_panel(median_pct, stats.typical_panel)}"
                if median_pct is not None else "No data"
            ),
            "items": model_items,
            "outliers": model_outlier_labels,
            "match_rate_items": match_rate_items,
            "summary": (
                (
                    f"Comparing {len(sample_stats)} samples × {len(pgs_ids)} models. "
                    + "Color = sample (diamond = sample median). "
                    + "Shape = model quality (\u2605 High, \u2B1F Normal, \u25A0 Moderate, \u25BC Low); "
                    + "open shape = outlier within that sample."
                )
                if sample_stats
                else (
                    f"{stats.direction_note} "
                    + f"{len(pct_by_id)} models plotted. "
                    + (f"Range: {min_pct:.1f}–{max_pct:.1f}. " if min_pct is not None and max_pct is not None else "")
                    + (f"Outliers marked: {', '.join(model_outlier_labels)}. " if model_outlier_labels else "No outliers detected. ")
                    + "Shape = model quality (\u2605 High, \u2B1F Normal, \u25A0 Moderate, \u25BC Low). "
                    + "Filled green = in typical range (25\u201375th pctl) with good match, "
                    + "dot grey = extreme or low match, open red = outlier."
                )
            ),
        }
        if len(rows) > large_chart_threshold:
            percentile_chart["rendererConfig"] = {
                "height": large_chart_height,
                "maxWidth": large_chart_max_width,
                "showSidePanel": False,
                "summaryPlacement": "none",
                "labelTiers": 12,
                "labelMaxVisible": 24,
                "labelMinGapZ": 0.18,
            }

        trait_header: list[dict[str, Any]] = [{
            "label": "Trait",
            "value": trait,
            "tone": "info",
            "subtext": (
                f"{efo_id} · {stats.scope_label} ({len(rows)} total)"
                if efo_id
                else f"{stats.scope_label} ({len(rows)} total)"
            ),
        }]
        if stats.axis_aligned:
            trait_header.append({
                "label": "Curated concept",
                "value": stats.curated_concept,
                "tone": "info",
                "subtext": f"Axis: {stats.curated_axis}" if stats.curated_axis else stats.curated_cluster,
            })

        # Key metrics as structured data for metric_list renderer.  Keep
        # four headline cards first so the expanded trait panel scans well.
        reliability_metrics: list[dict[str, Any]] = []
        headline_metrics: list[dict[str, Any]] = []
        secondary_metrics: list[dict[str, Any]] = []
        if reliability == "⚠ UNRELIABLE":
            reliability_metrics.append({
                "label": "⚠ DATA UNRELIABLE",
                "value": f"0 of {len(rows)} models usable",
                "tone": "danger",
                "subtext": "Low model coverage; interpret cautiously.",
            })
        elif reliability == "Partial match":
            reliability_metrics.append({
                "label": "⚠ Partial data",
                "value": f"{n_usable} of {len(rows)} models usable",
                "tone": "warning",
                "subtext": "Percentiles use usable models only.",
            })
        # Median leads: it is the robust headline number.  The quality-best
        # model's percentile is context — labeled "most reliable", never
        # "best", because for direction-dependent traits (intelligence,
        # longevity) "best" reads as "best outcome".
        if sample_stats:
            for s_label, s_stats in sample_stats.items():
                headline_metrics.append({
                    "label": f"Median — {s_label}",
                    "value": (
                        format_percentile_with_panel(s_stats.median_pct, s_stats.typical_panel)
                        if s_stats.median_pct is not None
                        else "N/A"
                    ),
                    "tone": s_stats.median_tone if s_stats.median_pct is not None else "neutral",
                    "subtext": f"{s_stats.scope_label} · {s_label}",
                })
        else:
            headline_metrics.append({
                "label": "Typical / Median (selected)",
                "value": (
                    format_percentile_with_panel(median_pct, stats.typical_panel)
                    if median_pct is not None
                    else "N/A"
                ),
                "tone": stats.median_tone if median_pct is not None else "neutral",
                "subtext": stats.scope_label,
            })
        if best_model_pctl is not None:
            best_usable_id = str(best_usable_row.get("pgs_id", "")) if best_usable_row else ""
            headline_metrics.append({
                "label": f"Most Reliable Model ({best_usable_id})",
                "value": format_percentile_with_panel(best_model_pctl, stats.best_model_panel),
                "tone": _stats_percentile_tone(stats, best_model_pctl),
                "subtext": f"Most reliable of {stats.n_scoped} {stats.model_scope.replace('_', '-')} model(s)",
            })
        else:
            headline_metrics.append({
                "label": "Most Reliable Model",
                "value": "N/A",
                "tone": "neutral",
                "subtext": (
                    stats.scope_label
                    if stats.n_scoped == 0
                    else f"No {stats.model_scope.replace('_', '-')} model with reference data"
                ),
            })
        headline_metrics.append({
            "label": "Heritability (h²)",
            "value": heritability,
            "tone": "neutral" if heritability != NO_MAPPED_H2 else "warning",
            "subtext": (
                "Population-level heredity context, not an individual causal percentage"
                if heritability != NO_MAPPED_H2
                else "No mapped population-level estimate for this trait"
            ),
        })
        headline_metrics.append({
            "label": "Models",
            "value": f"{stats.n_scoped} in scope / {len(rows)} total",
            "tone": "danger" if stats.n_scoped == 0 else "warning" if stats.n_scoped < len(rows) else "neutral",
            "subtext": stats.scope_label,
        })
        if stats.best_row is None:
            headline_metrics.append({
                "label": "Most Reliable Model",
                "value": "N/A",
                "tone": "neutral",
                "subtext": stats.scope_label,
            })
        else:
            best_sq = float(best_row.get("synthetic_quality") or 0)
            best_sq_label = str(best_row.get("synthetic_quality_label") or "")
            best_tier_metric = str(best_row.get("quality_tier_metric") or "No metric")
            headline_metrics.append({
                "label": f"Most Reliable Model ({best_pgs_id})",
                "value": f"{best_tier_metric} — score {best_sq:.0f}",
                "tone": _synthetic_quality_tone(best_sq_label),
                "subtext": (
                    f"Most reliable of {stats.n_scoped} {stats.model_scope.replace('_', '-')} "
                    f"model(s); match {float(best_row.get('match_rate') or 0):.1f}%"
                ),
            })
        if mean_pct is not None:
            secondary_metrics.append({
                "label": "Mean Percentile",
                "value": f"{mean_pct:.1f}",
                "tone": _stats_percentile_tone(stats, mean_pct),
                "subtext": stats.scope_label,
            })
        if std_pct is not None:
            secondary_metrics.append({
                "label": "Model Spread (SD)",
                "value": f"{std_pct:.1f} pts",
                "tone": "warning" if std_pct > 15 else "neutral",
                "subtext": "SD of model percentiles",
            })
        risk_ratio_val = _parse_risk_ratio(risk_vs_average)
        risk_tone = "warning" if risk_ratio_val is not None and risk_ratio_val >= 1.05 else "neutral"
        risk_basis = risk_basis_label(stats.n_risk_models)
        if best_risk and not best_risk.startswith("N/A"):
            secondary_metrics.append({
                "label": "Absolute Risk",
                "value": best_risk.split("(")[0].strip(),
                "tone": risk_tone,
                "subtext": (
                    f"pop. avg: {pop_avg_pct:.1f}%"
                    + (f" ({stats.prevalence_basis})" if stats.prevalence_basis else "")
                    + f" · {risk_basis}"
                    if pop_avg_pct is not None else risk_basis
                ),
            })
        else:
            secondary_metrics.append({
                "label": "Absolute Risk",
                "value": best_risk,
                "tone": "neutral",
                "subtext": stats.scope_label,
            })
        if len(scoped_rows) > 1:
            worst_pgs_id = str(worst_row.get("pgs_id", ""))
            worst_sq = float(worst_row.get("synthetic_quality") or 0)
            worst_sq_label = str(worst_row.get("synthetic_quality_label") or "")
            worst_tier_metric = str(worst_row.get("quality_tier_metric") or "No metric")
            secondary_metrics.append({
                "label": f"Worst Model ({worst_pgs_id})",
                "value": f"{worst_tier_metric} — score {worst_sq:.0f}",
                "tone": _synthetic_quality_tone(worst_sq_label),
                "subtext": f"Rank: {worst_sq_label}; match {float(worst_row.get('match_rate') or 0):.1f}%",
            })

        if risk_vs_average != "N/A":
            if risk_ratio_val is not None and risk_ratio_val >= 1.05:
                risk_direction = "higher than population"
            elif risk_ratio_val is not None and risk_ratio_val <= 0.95:
                risk_direction = "lower than population"
            else:
                risk_direction = "similar to population"
            secondary_metrics.append({
                "label": "Risk vs Average",
                "value": risk_vs_average,
                "tone": risk_tone,
                "subtext": f"{risk_direction} · {risk_basis}",
            })
        if stats.odds_vs_average is not None:
            secondary_metrics.append({
                "label": "Odds vs Average",
                "value": f"{stats.odds_vs_average:.2f}x",
                "tone": "neutral",
                "subtext": ODDS_VS_AVERAGE_HINT,
            })
        quality_dist = _quality_distribution(scoped_rows or rows)
        quality_text = _format_quality_distribution(quality_dist)
        if sum(quality_dist.values()) > 0:
            secondary_metrics.append({
                "label": "Quality Breakdown",
                "value": quality_text,
                "tone": _quality_distribution_tone(quality_dist),
                "subtext": "Counts by PRS model quality label",
            })
        direction_metrics: list[dict[str, Any]] = [{
            "label": "What the percentiles mean",
            "value": (
                f"Higher = {stats.curated_axis or stats.curated_concept}"
                if stats.axis_aligned
                else "Direction not curated"
            ),
            "tone": "info" if stats.axis_aligned else "neutral",
            "subtext": stats.direction_note,
        }]
        if stats.not_counted:
            direction_metrics.append({
                "label": "Listed, not counted",
                "value": f"{len(stats.not_counted)} of {stats.n_total} models",
                "tone": "warning",
                "subtext": "; ".join(
                    f"{item['pgs_id']}{' · ' + item['sample'] if item['sample'] else ''}: {item['reason']}"
                    for item in stats.not_counted
                ),
            })
        if stats.risk_phenotype and stats.n_risk_models:
            direction_metrics.append({
                "label": "Absolute risk basis",
                "value": stats.risk_phenotype.replace("_", " "),
                "tone": "neutral",
                "subtext": "Risk cards use this phenotype's models only; opposite phenotypes' risks do not compare.",
            })
        key_metrics = reliability_metrics + direction_metrics + headline_metrics + secondary_metrics

        quick_flags: list[dict[str, Any]] = [
            {"label": overall_signal, "tone": _trait_signal_tone(overall_signal)},
            {
                "label": f"Consistency: {consistency}",
                "tone": _trait_consistency_tone(consistency),
            },
            {
                "label": _percentile_badge_label(median_pct),
                "tone": stats.median_tone,
            },
            {
                "label": (
                    f"{len(outliers)} outlier model(s)"
                    if outliers
                    else "No outliers detected"
                ),
                "tone": "warning" if outliers else "good",
            },
            {
                "label": (
                    f"{len(high_confidence_rows)} of {len(rows)} high quality"
                    if len(high_confidence_rows) > 0
                    else f"No high-quality models in {len(rows)}"
                ),
                "tone": "good" if len(high_confidence_rows) >= 1 else "warning",
            },
            {
                "label": (
                    f"Spread {spread:.0f} pctl pts" if spread is not None else "Spread N/A"
                ),
                "tone": (
                    "danger"
                    if spread is not None and spread >= 35
                    else "warning"
                    if spread is not None and spread >= 15
                    else "good"
                    if spread is not None
                    else "neutral"
                ),
            },
        ]
        if reliability == "⚠ UNRELIABLE":
            quick_flags.insert(0, {
                "label": f"⚠ UNRELIABLE: 0 of {len(rows)} models have ≥50% model coverage",
                "tone": "danger",
            })
        elif reliability == "Partial match":
            quick_flags.insert(0, {
                "label": f"⚠ Only {n_usable} of {len(rows)} models have ≥50% match — percentiles may be inaccurate",
                "tone": "warning",
            })

        if best_risk and not best_risk.startswith("N/A"):
            quick_flags.append({
                "label": f"Best-model risk {best_risk.split('(')[0].strip()}",
                "tone": (
                    "warning"
                    if best_user_pct is not None
                    and pop_avg_pct is not None
                    and best_user_pct > pop_avg_pct
                    else "neutral"
                ),
            })
        if len(reported_traits) > 1:
            quick_flags.insert(0, {
                "label": f"Ontology group includes: {'; '.join(reported_traits)}",
                "tone": "info",
            })
        if stats.axis_aligned:
            quick_flags.insert(0, {
                "label": f"Curated axis: higher = {stats.curated_axis or stats.curated_concept}",
                "tone": "info",
            })
            if stats.flipped_ids:
                quick_flags.append({
                    "label": f"{len(stats.flipped_ids)} model(s) point the other way, flipped onto the axis",
                    "tone": "info",
                })
            in_review = [item for item in stats.not_counted if "review" in item["reason"]]
            if in_review:
                quick_flags.append({
                    "label": f"{len(in_review)} model(s) in curation review, not counted",
                    "tone": "warning",
                })
        else:
            quick_flags.append({
                "label": "Direction not curated: percentiles at face value",
                "tone": "neutral",
            })
        if stats.inverted_deposit_ids:
            quick_flags.append({
                "label": f"Inverted deposit: {', '.join(stats.inverted_deposit_ids)}",
                "tone": "warning",
            })

        summary_rows.append({
            "id": index,
            "trait": trait,
            "higher_percentile_means": (
                f"Higher = {stats.curated_axis or stats.curated_concept}"
                if stats.axis_aligned
                else "Not curated (face value)"
            ),
            "not_counted": len(stats.not_counted),
            "reported_traits": "; ".join(reported_traits),
            "trait_efo_id": efo_id,
            "reliability": reliability,
            "model_scope": stats.model_scope,
            "n_scoped": stats.n_scoped,
            "scope_label": stats.scope_label,
            "selected_ancestry": stats.selected_ancestry,
            "percentile_source": stats.percentile_source,
            "n_models": len(rows),
            "usable_models": n_usable,
            "overall_signal": overall_signal,
            "best_absolute_risk": best_risk,
            "population_average": f"{pop_avg_pct:.1f}%" if pop_avg_pct is not None else "N/A",
            "risk_vs_average": risk_vs_average,
            "risk_agreement": stats.risk_agreement,
            "heritability": heritability,
            "heritability_detail": heritability_detail,
            "heritability_metrics": heritability_metrics,
            "genome_file": genome_file,
            "best_model_pctl": (
                format_percentile_with_panel(best_model_pctl, stats.best_model_panel)
                if best_model_pctl is not None else "N/A"
            ),
            "highest_percentile": round(max_pct, 1) if max_pct is not None else "N/A",
            "typical_percentile": (
                " · ".join(sample_median_texts)
                if sample_stats and sample_median_texts
                else format_percentile_with_panel(median_pct, stats.typical_panel)
                if median_pct is not None else "N/A"
            ),
            "high_confidence_models": len(high_confidence_rows),
            "high_confidence_median": (
                round(high_confidence_median, 1)
                if high_confidence_median is not None
                else "N/A"
            ),
            "percentile_range": (
                f"{min_pct:.1f}–{max_pct:.1f}" if min_pct is not None and max_pct is not None else "N/A"
            ),
            "percentile_std": round(std_pct, 1) if std_pct is not None else "N/A",
            "outlier_count": len(outliers),
            "outlier_ids": ", ".join(outliers) if outliers else "",
            "consistency": consistency,
            "best_quality": best_quality,
            "best_metric": str(best_row.get("quality_tier_metric") or "N/A"),
            "best_pgs_id": best_pgs_id,
            "best_match_rate": (
                max(float(row.get("match_rate") or 0.0) for row in scoped_rows)
                if scoped_rows else 0.0
            ),
            "pgs_ids": ", ".join(pgs_ids),
            "pgs_links": _pgs_link_items(pgs_ids, quality_labels={
                str(row.get("pgs_id", "")): str(row.get("synthetic_quality_label") or "")
                for row in rows
            }),
            "publication_links": _publication_link_items(rows),
            "trait_header": trait_header,
            "key_metrics": key_metrics,
            "confidence_segments": confidence_segments,
            "percentile_chart": percentile_chart,
            "trait_quick_flags": quick_flags,
            "outlier_summary": outlier_detail,
        })
        summary_rows[-1]["ai_ask"] = json.dumps(
            _build_ai_links("trait_summary", summary_rows[-1])
        )

    if view_mode != "grouped" or not summary_rows:
        return summary_rows, columns, {}

    # Keep the open trait if it survived regrouping. A PGS selection belongs
    # to the individual view and must not override the first trait.
    if (
        not selected_result_id
        or any(r.get("pgs_id") == selected_result_id for r in results)
        or _trait_row_for_display(summary_rows, selected_result_id) is None
    ):
        selected_result_id = _concise_trait_label(str(summary_rows[0].get("trait") or ""))
    if not selected_result_id:
        return summary_rows, columns, {}

    trait = _concise_trait_label(selected_result_id)
    trait_row = _trait_row_for_display(summary_rows, trait)
    chart = _render_trait_chart(
        trait, trait_row, results, catalog=catalog, ancestry=ancestry,
        percentile_source=percentile_source, model_scope=model_scope,
        multi=multi, genotypes_path=genotypes_path,
    )
    chart["info"] = _trait_result_info(trait, trait_row)
    return summary_rows, columns, {selected_result_id: chart}


def build_results_grid(
    rows: list[dict[str, Any]],
    *,
    samples: list[dict] | None = None,
    sample_colors: dict[str, str] | None = None,
    selected_ancestry: str = "EUR",
    selected_reference_populations: list[str] | None = None,
    genome_build: str = "GRCh38",
    show_all_risk_estimates: bool = True,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Build grid rows, column definitions and column groups from plain snapshots.

    The sample registry supplies labels, colors and detected ancestries.
    Pass sample_colors to override its palette. Restoration is recorded per row.
    """
    from reflex_mui_datagrid.models import ColumnDef

    _POP_COLORS: dict[str, tuple[str, str]] = {
        "AFR": ("#f57f17", "#fff9c4"),
        "AMR": ("#d81b60", "#f8bbd0"),
        "EAS": ("#388e3c", "#c8e6c9"),
        "EUR": ("#1976d2", "#bbdefb"),
        "SAS": ("#8e24aa", "#e1bee7"),
    }
    _MATCH_RELIABILITY_COLORS: dict[str, str] = {
        "Usable": "#2e7d32",
        "⚠ Low match": "#f57f17",
        "⚠ UNRELIABLE": "#ffffff",
    }
    _MATCH_RELIABILITY_BG: dict[str, str] = {
        "Usable": "#e8f5e9",
        "⚠ Low match": "#fff3e0",
        "⚠ UNRELIABLE": "#c62828",
    }
    samples = samples or []
    selected_reference_populations = selected_reference_populations or []
    is_multi = len(samples) > 1
    if sample_colors is None:
        sample_colors = _sample_color_map(samples)

    cols: list[ColumnDef] = [
        ColumnDef(
            field="pgs_id", header_name="PGS ID", min_width=120,
            cell_renderer_type="url",
            cell_renderer_config={
                "baseUrl": "https://www.pgscatalog.org/score/",
                "suffixUrl": "/",
                "color": "#1565c0",
            },
        ),
    ]
    if is_multi:
        cols.append(ColumnDef(
            field="sample", header_name="Sample", min_width=110,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": {label: "#ffffff" for label in sample_colors},
                "bgColorMap": dict(sample_colors),
            },
        ))
    cols.extend([
        ColumnDef(
            field="trait_reported",
            header_name="Reported Trait",
            min_width=220,
            flex=1,
            description=(
                "PGS Catalog reported phenotype — the actual study outcome, "
                "not the mapped ontology term."
            ),
        ),
        ColumnDef(
            field="trait_efo",
            header_name="Mapped Trait",
            min_width=140,
            description=(
                "Ontology term curators mapped this score to. Several reported "
                "phenotypes can share one mapped trait."
            ),
        ),
        ColumnDef(
            field="higher_score_means",
            header_name="Higher score means",
            min_width=240,
            flex=1,
            description=(
                "What a higher percentile means for this score, curated from its paper "
                "with a verbatim quote. Colours follow the concept's valence: green is the "
                "favourable end, red only the alarming one."
            ),
        ),
        ColumnDef(
            field="curation_badge", header_name="Direction", min_width=150,
            description="Curation state of the score's direction (in review = shown, never coloured or counted).",
            cell_renderer_type="badge",
            cell_renderer_config=_CURATION_BADGE_STYLE,
        ),
        ColumnDef(
            field="heritability",
            header_name="Heritability (h²)",
            min_width=260,
            description=(
                "Population-level heritability for the trait, not an individual causal percentage."
            ),
        ),
        ColumnDef(
            field="match_reliability", header_name="Reliability", min_width=150,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": _MATCH_RELIABILITY_COLORS,
                "bgColorMap": _MATCH_RELIABILITY_BG,
            },
        ),
        ColumnDef(
            field="build_source", header_name="Build",
            min_width=110,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": {
                    "Native": "#2e7d32",
                    "⚠ Harmonized": "#e65100",
                },
                "bgColorMap": {
                    "Native": "#e8f5e9",
                    "⚠ Harmonized": "#fff3e0",
                },
            },
        ),
        ColumnDef(field="score", header_name="PRS Score", type="number", min_width=110),
        ColumnDef(
            field="percentile_num", header_name="Percentile", type="number",
            min_width=140,
            cell_renderer_type="progress_bar",
            cell_renderer_config={
                "color": "#5b5bd6", "trackColor": "#e0e0e0", "showValue": True,
            },
        ),
    ])

    comparison_populations = [
        sp
        for sp in selected_reference_populations
        if sp in SUPERPOPULATIONS
    ]
    if comparison_populations:
        for sp in comparison_populations:
            fg, bg = _POP_COLORS[sp]
            cols.append(ColumnDef(
                field=f"pct_{sp}_num",
                header_name=SUPERPOPULATION_LABELS[sp],
                description=f"{sp} — 1000 Genomes superpopulation",
                type="number",
                min_width=130,
                cell_renderer_type="progress_bar",
                cell_renderer_config={
                    "color": fg, "trackColor": bg, "showValue": True,
                },
            ))
        column_groups = [{
            "groupId": "pop_percentiles",
            "headerName": "Comparison Percentiles (1000G)",
            "children": [{"field": f"pct_{sp}_num"} for sp in comparison_populations],
        }]
    else:
        column_groups = []

    cols.extend([
        ColumnDef(
            field="percentile_method", header_name="Pct. Method",
            min_width=110,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": {
                    "1000G ref": "#2e7d32",
                    "calculated": "#1565c0",
                    "published mean/SD": "#1565c0",
                    "published quantiles": "#1565c0",
                    "No calibration": "#e65100",
                    "Insufficient coverage": "#c62828",
                    "unavailable": "#757575",
                },
                "bgColorMap": {
                    "1000G ref": "#e8f5e9",
                    "calculated": "#e3f2fd",
                    "published mean/SD": "#e3f2fd",
                    "published quantiles": "#e3f2fd",
                    "No calibration": "#fff3e0",
                    "Insufficient coverage": "#ffebee",
                    "unavailable": "#f5f5f5",
                },
            },
        ),
        ColumnDef(
            field="reference_audit_label", header_name="Ref. Audit",
            min_width=130,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": {
                    "OK": "#2e7d32",
                    "Warnings": "#e65100",
                    "Errors": "#c62828",
                    "No audit": "#757575",
                },
                "bgColorMap": {
                    "OK": "#e8f5e9",
                    "Warnings": "#fff3e0",
                    "Errors": "#ffebee",
                    "No audit": "#f5f5f5",
                },
            },
        ),
        ColumnDef(field="auroc", header_name="AUROC", type="number", min_width=80),
        ColumnDef(
            field="quality_label", header_name="Quality",
            min_width=100,
            cell_renderer_type="badge",
            cell_renderer_config={
                "colorMap": {
                    "High": "#2e7d32", "Moderate": "#f57f17",
                    "Low": "#c62828", "Very Low": "#c62828",
                },
                "bgColorMap": {
                    "High": "#e8f5e9", "Moderate": "#fff3e0",
                    "Low": "#ffebee", "Very Low": "#ffebee",
                },
            },
        ),
        ColumnDef(field="absolute_risk", header_name="Absolute Risk", min_width=180),
        ColumnDef(
            field="match_rate", header_name="Model Coverage", type="number",
            min_width=130,
            description=(
                "How much of the PRS model was found in this genome file. "
                "Low coverage means the result is less reliable."
            ),
            cell_renderer_type="progress_bar",
            cell_renderer_config={
                "color": "#43a047", "trackColor": "#e8e8e8", "showValue": True,
            },
        ),
    ])

    if show_all_risk_estimates:
        risk_method_fields: list[str] = []
        all_methods: list[str] = []
        for r in rows:
            for m in r.get("risk_estimate_methods", []):
                if m not in all_methods:
                    all_methods.append(m)

        for method_label in all_methods:
            field = f"risk_{method_label.replace(' ', '_').replace('²', '2').replace('(', '').replace(')', '')}"
            risk_method_fields.append(field)
            cols.append(ColumnDef(
                field=field,
                header_name=method_label,
                min_width=130,
                type="string",
            ))

        if risk_method_fields:
            column_groups.append({
                "groupId": "risk_estimates",
                "headerName": "Absolute Risk by Method",
                "children": [{"field": f} for f in risk_method_fields],
            })

    # Multi-sample: cross-sample percentile lookup so each row's bell curve
    # can overlay every sample's marker for the same PGS ID (CLI-style).
    sample_pcts_by_pgs: dict[str, list[tuple[str, float]]] = {}
    if is_multi:
        for rr in rows:
            rr_pgs = str(rr.get("pgs_id") or "")
            rr_label = _result_sample(rr)
            rr_pct = _parse_percent_text(rr.get("percentile"))
            if rr_pgs and rr_label and rr_pct is not None:
                sample_pcts_by_pgs.setdefault(rr_pgs, []).append((rr_label, rr_pct))

    output_rows: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        pct_str = r.get("percentile", "")
        pct_num: float | str = "N/A"
        if pct_str:
            try:
                pct_num = float(pct_str)
            except (TypeError, ValueError):
                pass

        method_raw = r.get("percentile_method", "")
        method_label = {
            "reference_panel": "1000G ref",
            "theoretical": "calculated",
            "theoretical_matched_terms": "calculated (scored variants)",
            "published_statistics": "published mean/SD",
            "published_quantiles": "published quantiles",
            "auroc_approx": "No calibration",
            "insufficient_coverage": "Insufficient coverage",
            "strict_partial_score": "Strict partial score",
            "strict_unsupported_formula": "Strict: formula not computed",
            "": "unavailable",
        }.get(method_raw, method_raw)

        auroc_raw = r.get("auroc", "")
        auroc_num: float | str = "N/A"
        if auroc_raw:
            try:
                auroc_num = float(auroc_raw)
            except (TypeError, ValueError):
                pass

        # Keep source labels compact; detailed methodology lives in the collapsible guide.
        ref_source = r.get("reference_source", "")
        ref_source_detail = ref_source
        ref_audit_status = str(r.get("reference_audit_status") or "")
        ref_audit_issues = _reference_audit_issue_text(str(r.get("reference_audit_issues") or ""))
        ref_audit_warning_count = int(r.get("reference_audit_warning_count") or 0)
        ref_audit_error_count = int(r.get("reference_audit_error_count") or 0)
        if ref_audit_status in {"warning", "error"}:
            ref_source_detail = (
                f"{ref_source}; audit {ref_audit_status}: "
                f"{ref_audit_error_count} error(s), {ref_audit_warning_count} warning(s)"
                + (f" ({ref_audit_issues})" if ref_audit_issues else "")
            )

        # Build effect size + classification detail for the CSV and compact metric cards.
        effect_size_val = r.get("effect_size", "")
        classification_val = r.get("classification", "")
        effect_size_detail = " | ".join(
            p for p in [effect_size_val, classification_val] if p
        ) or "N/A"

        percentile_items: list[dict[str, Any]] = []
        percentile_outliers: list[str] = []
        primary_pop = str(r.get("selected_ancestry") or selected_ancestry)
        displayed_populations = reference_population_codes(
            primary_pop,
            selected_reference_populations,
        )
        for sp in displayed_populations:
            pct_for_pop = _parse_percent_text(r.get(f"pct_{sp}"))
            if pct_for_pop is None and sp == primary_pop and isinstance(pct_num, float):
                pct_for_pop = pct_num
            if pct_for_pop is not None:
                label = SUPERPOPULATION_LABELS.get(sp, sp)
                if sp == primary_pop:
                    label = f"{label} (native/default)"
                percentile_items.append({
                    "label": label,
                    "value": pct_for_pop,
                    "tone": direction_tone(pct_for_pop, r),
                })
                if pct_for_pop >= 90 or pct_for_pop < 10:
                    percentile_outliers.append(SUPERPOPULATION_LABELS.get(sp, sp))
        if not percentile_items and isinstance(pct_num, float):
            selected_pop = str(r.get("selected_ancestry") or selected_ancestry)
            percentile_items.append({
                "label": SUPERPOPULATION_LABELS.get(selected_pop, selected_pop),
                "value": pct_num,
                "tone": direction_tone(pct_num, r),
            })
            if pct_num >= 90 or pct_num < 10:
                percentile_outliers.append(SUPERPOPULATION_LABELS.get(selected_pop, selected_pop))
        # Multi-sample: overlay every other sample's percentile for this
        # PGS ID as a sample-colored diamond, mirroring the CLI comparison.
        row_sample_label = _result_sample(r)
        if is_multi:
            for peer_label, peer_pct in sample_pcts_by_pgs.get(str(r.get("pgs_id") or ""), []):
                if peer_label == row_sample_label:
                    continue
                percentile_items.append({
                    "label": f"{peer_label} (sample)",
                    "value": peer_pct,
                    "symbol": "diamond",
                    "markerSize": 12,
                    "markerColor": sample_colors.get(peer_label, ""),
                })
        absolute_risk_percent = r.get("absolute_risk_percent")
        absolute_risk_value = (
            float(absolute_risk_percent)
            if isinstance(absolute_risk_percent, int | float)
            else None
        )
        population_average_percent = r.get("population_average_percent")
        population_average_value = (
            float(population_average_percent)
            if isinstance(population_average_percent, int | float)
            else None
        )
        risk_ratio_raw = r.get("risk_ratio_value")
        risk_ratio = (
            float(risk_ratio_raw)
            if isinstance(risk_ratio_raw, int | float)
            else None
        )
        match_rate = float(r.get("match_rate") or 0.0)
        variants_matched = r.get("variants_matched", 0)
        variants_total = r.get("variants_total", 0)
        # Weight-mass coverage (C_wt): the reliability signal the percentile
        # is actually judged on (F9/F20) — distinct from the count match_rate.
        cwt_raw = r.get("weight_mass_coverage")
        cwt_value = float(cwt_raw) if isinstance(cwt_raw, int | float) else None
        cwt_pct = cwt_value * 100.0 if cwt_value is not None else None
        percentile_reliable = bool(r.get("percentile_reliable", True))
        percentile_caveat = str(r.get("percentile_caveat") or "")
        # VCF-build vs scoring-build mismatch (non-blocking warning).
        build_mismatch = bool(r.get("build_mismatch"))
        detected_build = str(r.get("detected_genome_build") or "")
        scored_build = str(genome_build or "")
        z_raw = r.get("z_score")
        z_value = float(z_raw) if isinstance(z_raw, int | float) else None
        ref_mean_raw = r.get("reference_mean")
        ref_mean_v = float(ref_mean_raw) if isinstance(ref_mean_raw, int | float) else None
        ref_std_raw = r.get("reference_std")
        ref_std_v = float(ref_std_raw) if isinstance(ref_std_raw, int | float) else None
        population_values = [
            float(item["value"])
            for item in percentile_items
            if isinstance(item.get("value"), int | float)
        ]
        percentile_value = pct_num if isinstance(pct_num, float) else None
        risk_withheld = row_risk_withheld(r)
        odds_raw = r.get("odds_ratio_vs_average")
        odds_vs_average = float(odds_raw) if risk_withheld and isinstance(odds_raw, int | float) else None
        chart_takeaway = _absolute_risk_takeaway(
            trait=str(r.get("trait") or ""),
            percentile=percentile_value,
            user_pct=absolute_risk_value,
            pop_pct=population_average_value,
            risk_ratio=risk_ratio,
        )
        row_summary = str(r.get("summary") or "").strip()
        if row_summary and row_summary not in chart_takeaway:
            chart_takeaway = f"{chart_takeaway} {row_summary}"
        means_text = higher_score_means(r)
        badge_label, badge_tone = curation_badge(r)
        if curation_status(r) is not None:
            chart_takeaway = f"{means_text}. {chart_takeaway}"
        h2_summary, _, h2_metrics = _trait_heritability_summary(
            [r], selected_ancestry=_sample_ancestry_for_row(r, samples, selected_ancestry),
        )
        percentile_side_items: list[dict[str, Any]] = [
            {
                "label": "Higher score means",
                "value": badge_label,
                "tone": badge_tone,
                "subtext": means_text,
            },
            {
                "label": "Your percentile",
                "value": (
                    f"{percentile_value:.1f}th"
                    if percentile_value is not None
                    else "Not available"
                ),
                "tone": direction_tone(percentile_value, r),
                "subtext": _percentile_badge_label(percentile_value),
            },
            {
                "label": "Absolute risk",
                "value": (
                    f"{absolute_risk_value:.1f}%"
                    if absolute_risk_value is not None
                    else "N/A"
                ),
                "tone": _absolute_risk_tone(absolute_risk_value, risk_ratio),
                "subtext": (
                    _withheld_risk_hint(r) if risk_withheld else _absolute_risk_label(
                        absolute_risk_value,
                        percentile_value,
                        risk_ratio,
                    ) + _basis_note(r)
                ),
            },
            {
                "label": "Heritability (h²)",
                "value": h2_summary,
                "tone": "neutral" if h2_summary != "No mapped h²" else "warning",
                "subtext": (
                    "Population-level heredity context"
                    if h2_summary != "No mapped h²"
                    else "No mapped population-level estimate"
                ),
            },
            {
                "label": "Scoring method",
                "value": method_label,
                "tone": _percentile_method_tone(method_label),
                "subtext": f"Model coverage {match_rate:.1f}%",
            },
            {
                "label": "Model quality",
                "value": r.get("quality_label", "N/A") or "N/A",
                "tone": _quality_tone(str(r.get("quality_label") or "")),
                "subtext": (
                    f"AUROC {auroc_num}"
                    if auroc_num != "N/A"
                    else "AUROC unavailable"
                ),
            },
        ]
        # Surface the C_wt reliability caveat prominently when the percentile
        # is flagged unreliable — the value stays shown, never silently dropped.
        # Without a percentile there is nothing to flag as low coverage: the
        # caveat then says why no population calibration exists.
        if not percentile_reliable and percentile_caveat:
            if pct_num == "N/A":
                percentile_side_items.insert(0, {
                    "label": "No calibrated percentile",
                    "value": "N/A",
                    "tone": "neutral",
                    "subtext": percentile_caveat,
                })
            else:
                percentile_side_items.insert(0, {
                    "label": "⚠ Low-coverage percentile",
                    "value": f"C_wt {cwt_pct:.0f}%" if cwt_pct is not None else "Unreliable",
                    "tone": "warning",
                    "subtext": percentile_caveat,
                })
        # Non-blocking warning when the uploaded VCF's detected build differs
        # from the build the score was computed on.
        if build_mismatch:
            percentile_side_items.insert(0, {
                "label": "⚠ Genome build mismatch",
                "value": f"VCF looks {detected_build}" if detected_build else "Build differs",
                "tone": "warning",
                "subtext": (
                    f"This VCF was detected as {detected_build or 'a different build'} but was "
                    f"scored on {scored_build or 'the selected build'}. Match rate and percentile "
                    "may be unreliable — results are still shown, not blocked."
                ),
            })
        if r.get("is_harmonized"):
            orig_build = str(r.get("original_genome_build", "") or "")
            percentile_side_items.append({
                "label": "Build source",
                "value": "Harmonized",
                "tone": "warning",
                "subtext": (
                    f"Cross-build score lifted over from {orig_build} to {scored_build or 'GRCh38'}. "
                    "Coordinate liftover is never a complete, 100%-reliable remap — some variants "
                    "are dropped or mismapped, so coverage and percentile carry extra uncertainty."
                    if orig_build
                    else "Cross-build coordinate liftover applied; never a complete remap, so "
                    "some variants are dropped or mismapped and carry extra uncertainty."
                ),
            })
        if len(population_values) > 1:
            percentile_side_items.append({
                "label": "Population spread",
                "value": _format_percentile_spread(population_values),
                "tone": "info",
                "subtext": "Across available 1000G populations",
            })
        percentile_chart = {
            "score": percentile_value,
            "scoreLabel": (
                (
                    f"{row_sample_label or 'You'}: {pct_num:.1f} of 100 ({primary_pop})"
                    if is_multi
                    else f"You: {pct_num:.1f} of 100 ({primary_pop})"
                )
                if percentile_value is not None
                else "No percentile"
            ),
            "items": percentile_items,
            "outliers": percentile_outliers,
            "summary": "",
            "interpretation": chart_takeaway,
            "sideItems": percentile_side_items,
        }
        risk_context_items: list[dict[str, Any]] = [
            {
                "label": "Estimated absolute risk",
                "value": (
                    f"{absolute_risk_value:.1f}%"
                    if absolute_risk_value is not None
                    else "N/A"
                ),
                "tone": _absolute_risk_tone(absolute_risk_value, risk_ratio),
                "subtext": (
                    _withheld_risk_hint(r) if risk_withheld else _absolute_risk_label(
                        absolute_risk_value,
                        pct_num if isinstance(pct_num, float) else None,
                        risk_ratio,
                    ) + _basis_note(r)
                ),
            },
            {
                "label": "Heritability (h²)",
                "value": h2_summary,
                "tone": "neutral" if h2_summary != "No mapped h²" else "warning",
                "subtext": (
                    "Population-level heredity: trait variation statistically associated with genetics, not a personal causal percentage."
                ),
            },
            {
                "label": "Population average",
                "value": (
                    f"{population_average_value:.1f}%"
                    if population_average_value is not None
                    else "N/A"
                ),
                "tone": "neutral",
                "subtext": "Baseline risk",
            },
            (
                {
                    "label": "Odds vs average",
                    "value": f"{odds_vs_average:.2f}x",
                    "tone": "neutral",
                    "subtext": ODDS_VS_AVERAGE_HINT,
                }
                if odds_vs_average is not None
                else {
                    "label": "Relative to average",
                    "value": f"{risk_ratio:.2f}x" if risk_ratio is not None else "N/A",
                    "tone": _absolute_risk_tone(absolute_risk_value, risk_ratio),
                    "subtext": "Ratio can be high even when absolute risk is low",
                }
            ),
            {
                "label": "Population percentile spread",
                "value": _format_percentile_spread(population_values),
                "tone": "info" if len(population_values) > 1 else "neutral",
                "subtext": (
                    "Across available 1000G populations"
                    if len(population_values) > 1
                    else "Enable all populations to compare"
                ),
            },
        ]
        if h2_metrics:
            risk_context_items.append({
                "label": "What h² means",
                "value": "Population-level",
                "tone": "neutral",
                "subtext": "Fraction of trait variation statistically associated with genetics, not an individual causal percentage.",
            })
            for metric in h2_metrics:
                population = str(metric.get("population") or "Population")
                source = str(metric.get("source") or "heritability table")
                confidence = str(metric.get("confidence") or "unknown")
                risk_context_items.append({
                    "label": f"h² {population}",
                    "value": f"{metric.get('h2', 'N/A')} ({source})",
                    "tone": "neutral",
                    "subtext": (
                        f"Risk {metric.get('risk', 'N/A')}; "
                        f"{metric.get('ratio', 'N/A')} vs population average; "
                        f"{confidence} confidence."
                    ),
                })
        else:
            risk_context_items.append({
                "label": "Heritability (h²)",
                "value": str(r.get("heritability") or "N/A"),
                "tone": "neutral",
                "subtext": "No mapped population-level estimate.",
            })
        if match_rate < 10:
            match_tone = "danger"
        elif match_rate < 50:
            match_tone = "warning"
        else:
            match_tone = "good"
        model_context_items: list[dict[str, Any]] = [
            {
                "label": "Curated direction",
                "value": badge_label,
                "tone": badge_tone,
                "subtext": f"{means_text}. {direction_detail(r)}",
            },
            {
                "label": "Model quality",
                "value": r.get("quality_label", "N/A") or "N/A",
                "tone": _quality_tone(str(r.get("quality_label") or "")),
                "subtext": (
                    f"AUROC {auroc_num}: how well this PRS separated affected vs unaffected people in evaluation; "
                    "below 0.60 is weak discrimination."
                    if auroc_num != "N/A"
                    else "AUROC unavailable; model discrimination was not reported."
                ),
            },
            {
                "label": "Model coverage",
                "value": f"{match_rate:.1f}%",
                "tone": match_tone,
                "subtext": _match_rate_explanation(
                    match_rate,
                    variants_matched,
                    variants_total,
                    r.get("variants_observed", 0),
                    r.get("variants_assumed_hom_ref", 0),
                    r.get("variants_unscorable_absent", 0),
                    r.get("variants_no_call", 0),
                    str(r.get("genotype_input_mode") or ""),
                ),
            },
            {
                "label": "Weight-mass coverage (C_wt)",
                "value": f"{cwt_pct:.0f}%" if cwt_pct is not None else "N/A",
                "tone": (
                    "neutral" if cwt_pct is None
                    else "danger" if cwt_pct < 20 else "good"
                ),
                "subtext": (
                    "Share of the score's total effect-weight (Σ|β|) matched in this genome — "
                    "the reliability signal the percentile is judged on. Unlike model coverage "
                    "(plain variant count), this weights each variant by its effect size; below "
                    "20% the percentile is treated as a low-coverage artifact."
                ),
            },
            {
                "label": "Standardized score (z)",
                "value": f"{z_value:.2f}" if z_value is not None else "N/A",
                "tone": "neutral",
                "subtext": (
                    f"Your PRS is {z_value:+.2f} SD from the reference mean "
                    f"(mean {ref_mean_v:.3g}, SD {ref_std_v:.3g}); the percentile is Φ(z)."
                    if z_value is not None and ref_mean_v is not None and ref_std_v is not None
                    else "How many standard deviations your score sits from the reference "
                    "population mean; the percentile is derived from this."
                ),
            },
            {
                "label": "Source study",
                "value": _publication_display_label(r),
                "tone": "neutral",
                "subtext": _publication_detail_text(r),
            },
            {
                "label": "Evaluation population",
                "value": r.get("ancestry", "N/A") or "N/A",
                "tone": "neutral",
                "subtext": "Population used in the PGS Catalog evaluation metadata.",
            },
            {
                "label": "Risk-method agreement",
                "value": r.get("risk_agreement", "N/A") or "N/A",
                "tone": {
                    "high": "good",
                    "moderate": "warning",
                    "low": "danger",
                    "single": "neutral",
                }.get(str(r.get("risk_agreement") or ""), "neutral"),
                "subtext": (
                    "Agreement between absolute-risk calculation methods, not model accuracy. "
                    "It can be high even when AUROC is low."
                ),
            },
            {
                "label": "Effect size",
                "value": effect_size_val or "N/A",
                "tone": "neutral",
                "subtext": (
                    f"{classification_val}. Effect size estimates risk per PRS unit or SD in the evaluation study."
                    if classification_val
                    else "PGS Catalog effect size; separate from AUROC discrimination."
                ),
            },
        ]
        if ref_audit_status in {"warning", "error"}:
            model_context_items.append({
                "label": "Reference audit",
                "value": "Warnings" if ref_audit_status == "warning" else "Errors",
                "tone": "warning" if ref_audit_status == "warning" else "danger",
                "subtext": (
                    f"{ref_audit_error_count} error(s), {ref_audit_warning_count} warning(s). "
                    f"{ref_audit_issues or 'See percentile audit sidecar.'}"
                ),
            })
        reference_audit_label = {
            "pass": "OK",
            "warning": "Warnings",
            "error": "Errors",
            "not available": "No audit",
            "": "No audit",
        }.get(ref_audit_status, ref_audit_status)
        if match_rate < 10:
            match_reliability = "⚠ UNRELIABLE"
        elif match_rate < 50:
            match_reliability = "⚠ Low match"
        else:
            match_reliability = "Usable"

        suggestion_badges = [{
            "label": _percentile_badge_label(pct_num if isinstance(pct_num, float) else None),
            "tone": direction_tone(pct_num if isinstance(pct_num, float) else None, r),
        }]
        if curation_status(r) in ("in_review", "no_direction"):
            suggestion_badges.insert(0, {
                "label": "Direction in curation review — not coloured or counted in trait summaries",
                "tone": "warning",
            })
        if has_inverted_deposit(r):
            suggestion_badges.insert(0, {
                "label": "Inverted deposit: the direction describes the file you scored, not its paper",
                "tone": "warning",
            })
        if match_rate < 10:
            suggestion_badges.insert(0, {
                "label": "⚠ UNRELIABLE — very low match, percentile is meaningless",
                "tone": "danger",
            })
        elif match_rate < 50:
            suggestion_badges.insert(0, {
                "label": "⚠ Low match — percentile may be inaccurate",
                "tone": "warning",
            })
        else:
            suggestion_badges.append({
                "label": "Match rate usable",
                "tone": "good",
            })
        if not percentile_reliable and pct_num != "N/A":
            suggestion_badges.insert(0, {
                "label": "⚠ Low weight-mass coverage — percentile may be a coverage artifact",
                "tone": "warning",
            })
        if build_mismatch:
            suggestion_badges.insert(0, {
                "label": (
                    f"⚠ Build mismatch — VCF looks {detected_build or 'different'}, "
                    f"scored on {scored_build or 'selected build'}"
                ),
                "tone": "warning",
            })
        if ref_audit_status in {"warning", "error"}:
            suggestion_badges.append({
                "label": (
                    f"Reference audit: {ref_audit_error_count} error(s), "
                    f"{ref_audit_warning_count} warning(s)"
                ),
                "tone": "warning" if ref_audit_status == "warning" else "danger",
            })

        build_source = "⚠ Harmonized" if r.get("is_harmonized") else "Native"

        row: dict[str, Any] = {
            "id": i,
            "pgs_id": r.get("pgs_id", ""),
            "sample": row_sample_label,
            "build_source": build_source,
            "match_reliability": match_reliability,
            "trait": r.get("trait_reported") or r.get("trait", ""),
            "trait_reported": r.get("trait_reported") or r.get("trait", ""),
            "trait_efo": r.get("trait_efo", ""),
            "higher_score_means": means_text,
            "curation_badge": badge_label,
            "score": r.get("score", 0),
            "percentile_num": pct_num,
            "percentile_method": method_label,
            "reference_audit_label": reference_audit_label,
            "auroc": auroc_num,
            "quality_label": r.get("quality_label", ""),
            "heritability": h2_summary,
            "ancestry": r.get("ancestry", ""),
            "reference_status": r.get("reference_status", ""),
            "match_rate": r.get("match_rate", 0),
            "variants_text": f"{r.get('variants_matched', 0)} / {r.get('variants_total', 0)}",
            "effect_size": r.get("effect_size", ""),
            "risk_level": r.get("risk_level", ""),
            "risk_hint": r.get("risk_hint", ""),
            "summary": r.get("summary", ""),
            "all_population_percentiles": r.get("all_population_percentiles", ""),
            "reference_source_detail": ref_source_detail,
            "reference_audit_status": ref_audit_status,
            "reference_audit_warning_count": ref_audit_warning_count,
            "reference_audit_error_count": ref_audit_error_count,
            "reference_audit_issues": ref_audit_issues,
            "effect_size_detail": effect_size_detail,
            "absolute_risk": r.get("absolute_risk", ""),
            "absolute_risk_detail": r.get("absolute_risk_detail", ""),
            "heritability_detail": r.get("heritability_detail", ""),
            "risk_agreement": r.get("risk_agreement", ""),
            "risk_context": risk_context_items,
            "model_context": model_context_items,
            "publication_links": _publication_link_items([r]),
            "population_percentiles_chart": percentile_chart,
            "population_percentiles_summary": chart_takeaway,
            "result_suggestions": suggestion_badges,
            "ai_ask": json.dumps(_build_ai_links("score", r)),
        }

        if show_all_risk_estimates:
            for method_label_key, risk_text in r.get("risk_estimates_by_method", {}).items():
                field = f"risk_{method_label_key.replace(' ', '_').replace('²', '2').replace('(', '').replace(')', '')}"
                row[field] = risk_text

        if comparison_populations:
            for sp in comparison_populations:
                val_str = r.get(f"pct_{sp}", "")
                val_num: float | str = "N/A"
                if val_str:
                    try:
                        val_num = float(val_str)
                    except (TypeError, ValueError):
                        pass
                row[f"pct_{sp}_num"] = val_num

        output_rows.append(row)

    return output_rows, [c.dict() for c in cols], column_groups


class PRSComputeStateMixin(rx.State, mixin=True):
    """Reusable mixin for PRS score selection, computation, and result display.

    Designed for inheritance: any Reflex state class that also inherits
    ``LazyFrameGridMixin`` can mix this in to get the full PRS workflow.

    Input contract -- the host app must provide genotype data via one of
    (in order of preference):
    1. **LazyFrame (recommended)** -- call ``set_prs_genotypes_lf(lf)`` with a
       ``pl.scan_parquet()`` LazyFrame.  Memory-efficient and avoids redundant
       I/O when computing multiple scores.
    2. **Parquet path (fallback)** -- set ``prs_genotypes_path`` to a string.
       The mixin calls ``pl.scan_parquet()`` internally if no LazyFrame is set.

    The mixin reads ``genome_build``, ``cache_dir``, and ``status_message``
    from whatever parent state provides them (e.g. AppState).
    """

    selected_pgs_ids: list[str] = []
    _selected_in_view: tuple[Any, ...] = ()
    prs_results: list[dict] = []
    prs_results_rows: list[dict] = []
    prs_results_columns: list[dict] = []
    prs_results_column_groups: list[dict] = []
    trait_summary_rows: list[dict] = []
    trait_summary_columns: list[dict] = []
    trait_summary_visible: bool = False
    prs_view_mode: str = "grouped"
    prs_computing: bool = False
    prs_progress: int = 0
    low_match_warning: bool = False
    compute_scores_loaded: bool = False
    prs_engine: str = PRSEngine.DUCKDB.value
    prs_genotypes_path: str = ""
    # Multi-sample registry: [{"label": str, "path": str, "color": str}, ...].
    # A single-sample run has exactly one entry (kept in sync by
    # ``load_genotypes``); ``load_samples`` is the multi-sample entry point.
    prs_samples: list[dict] = []
    selected_ancestry: str = "EUR"
    trait_model_scope: str = "high_moderate"
    trait_percentile_source: str = "native"
    trait_dashboard_population: str = "native"
    trait_group_by: str = TRAIT_GROUP_BY_CONCEPT
    compute_all_populations: bool = False
    selected_reference_populations: list[str] = []
    show_reference_AFR: bool = False
    show_reference_AMR: bool = False
    show_reference_EAS: bool = False
    show_reference_EUR: bool = False
    show_reference_SAS: bool = False
    show_all_risk_estimates: bool = True
    include_harmonized: bool = True
    refresh_reference_cache_before_compute: bool = False
    # WGS reference-allele fill (default off). Recovered and unrestored
    # result rows are stored in separate lists so the checkbox can switch
    # without recomputing when both caches already cover the selection.
    reference_restoration: bool = False
    percentile_basis: str = PercentileBasis.REFERENCE_PANEL.value
    prs_results_unrestored: list[dict] = []
    prs_results_restored: list[dict] = []
    _reuse_restoration_cache: bool = False
    prs_catalog_query: str = ""

    # --- Chart selection state (Altair / Vega-Lite) ---
    selected_result_id: str = ""
    selected_result_sample: str = ""
    # Extract-only: keep this sample's N largest |contribution| after the
    # genotype join. ``0`` = all joined variants. Never applied to
    # ``compute_selected_prs`` / ``compute_prs``.
    contribution_top_n: int = 500
    selected_result_spec: dict = {}
    selected_result_html: str = ""
    # Pre-estimated pixel height for the report iframe, sized from the model
    # count so it renders ~correct immediately instead of mounting short and
    # visibly growing (the residual "jumping height").  The in-iframe postMessage
    # auto-height then trims any leftover slack.  Default covers a small report.
    selected_result_html_height: str = "900px"
    selected_result_info: dict = {}
    chart_mode: str = "single"

    _scores_initialized: bool = False
    _compute_scores_lf: pl.LazyFrame | None = None
    _grid_score_ids: list[str] = []
    _trait_chart_scope: str = ""
    _prs_genotypes_lf: pl.LazyFrame | None = None

    @rx.var
    def prs_results_preview_rows(self) -> list[dict]:
        """First 10 PRS result rows shown above the overflow dropdown."""
        return preview_result_rows(self.prs_results_rows)

    @rx.var
    def prs_results_overflow_rows(self) -> list[dict]:
        """PRS result rows after the first 10, shown in the dropdown table."""
        return overflow_result_rows(self.prs_results_rows)

    @rx.var
    def prs_results_overflow_label(self) -> str:
        n = len(self.prs_results_rows) - VISIBLE_RESULT_ROWS
        return f"Show {n} more scores" if n > 0 else ""

    @rx.var
    def prs_results_table_height(self) -> str:
        """CSS height for the open PRS result table (at most 10 rows)."""
        return result_grid_height(
            min(len(self.prs_results_rows), VISIBLE_RESULT_ROWS),
            VISIBLE_RESULT_ROWS,
            grouped_headers=True,
        )

    @rx.var
    def prs_results_overflow_table_height(self) -> str:
        """CSS height for the collapsed extra PRS rows."""
        return result_grid_height(
            max(len(self.prs_results_rows) - VISIBLE_RESULT_ROWS, 0),
            _OVERFLOW_RESULT_VISIBLE_ROWS,
            grouped_headers=True,
        )

    @rx.var
    def trait_summary_preview_rows(self) -> list[dict]:
        """First 10 trait rows shown above the overflow dropdown."""
        return preview_result_rows(self.trait_summary_rows)

    @rx.var
    def trait_summary_overflow_rows(self) -> list[dict]:
        """Trait rows after the first 10, shown in the dropdown table."""
        return overflow_result_rows(self.trait_summary_rows)

    @rx.var
    def trait_summary_overflow_label(self) -> str:
        n = len(self.trait_summary_rows) - VISIBLE_RESULT_ROWS
        return f"Show {n} more traits" if n > 0 else ""

    @rx.var
    def trait_results_table_height(self) -> str:
        """CSS height for the open trait table (at most 10 rows)."""
        return result_grid_height(
            min(len(self.trait_summary_rows), VISIBLE_RESULT_ROWS),
            VISIBLE_RESULT_ROWS,
        )

    @rx.var
    def trait_results_overflow_table_height(self) -> str:
        """CSS height for the collapsed extra trait rows."""
        return result_grid_height(
            max(len(self.trait_summary_rows) - VISIBLE_RESULT_ROWS, 0),
            _OVERFLOW_RESULT_VISIBLE_ROWS,
        )

    @rx.var
    def selected_ai_links(self) -> list[dict[str, str]]:
        """Ask-AI buttons for the selected (or first) result, shown above the table."""
        return ai_links_for_selection(
            self.prs_view_mode,
            self.selected_result_id,
            self.prs_results_rows,
            self.trait_summary_rows,
        )

    @rx.var
    def contribution_top_n_label(self) -> str:
        """Select value for the extract-only top-N control."""
        return contribution_top_n_choice(self.contribution_top_n)

    def set_contribution_top_n(self, value: str | int | list[str]) -> None:
        """Set extract-only top-N. Does not recompute the displayed PRS."""
        self.contribution_top_n = parse_contribution_top_n(value)

    @rx.var
    def can_extract_contributions(self) -> bool:
        """Extract is ready when genotypes and a catalog or result PGS ID exist."""
        if self.prs_view_mode != "individual" or not self.prs_genotypes_path:
            return False
        return bool(self.selected_result_id or self.selected_pgs_ids)

    def set_prs_view_mode(self, mode: str | list[str]) -> None:
        """Switch between 'individual' and 'grouped' result views."""
        value = mode if isinstance(mode, str) else (mode[0] if mode else "grouped")
        self.prs_view_mode = value
        if value == "grouped" and self.prs_results and not self.trait_summary_rows:
            self.build_trait_summary()

    def set_prs_engine(self, value: str) -> None:
        """Switch PRS computation engine: 'polars' (default) or 'duckdb'."""
        try:
            self.prs_engine = PRSEngine(value).value
        except ValueError:
            self.prs_engine = PRSEngine.POLARS.value

    def set_selected_ancestry(self, value: str) -> None:
        """Set the ancestry superpopulation used as a native-panel fallback.

        Called by autodetection (majority vote) and by the trait dashboard
        Population dropdown. There is no toolbar selector.
        """
        self.selected_ancestry = value
        if self.prs_results and self.prs_view_mode == "grouped":
            self.build_trait_summary()

    def set_trait_group_by(self, value: str | list[str]) -> None:
        """Switch trait grouping between mapped ontology and reported phenotype."""
        self.trait_group_by = normalize_trait_group_by(value)
        if self.prs_results:
            self.build_trait_summary()

    def set_trait_model_scope(self, value: str | list[str]) -> None:
        """Restrict trait-summary cards to a quality threshold."""
        scope = value if isinstance(value, str) else (value[0] if value else "high_moderate")
        if scope not in {"usable", "all", "high_quality", "high_moderate"}:
            scope = "high_moderate"
        self.trait_model_scope = scope
        if self.prs_results:
            self.build_trait_summary()

    def set_trait_percentile_source(self, value: str | list[str]) -> None:
        """Use model-native or selected-population percentiles in the trait summary."""
        source = value if isinstance(value, str) else (value[0] if value else "native")
        if source not in {"native", "selected"}:
            source = "native"
        self.trait_percentile_source = source
        if source == "native":
            self.trait_dashboard_population = "native"
        elif self.trait_dashboard_population == "native":
            self.trait_dashboard_population = self.selected_ancestry
        if self.prs_results:
            self.build_trait_summary()

    def set_trait_dashboard_population(self, value: str | list[str]) -> None:
        """Set the population the trait dashboard cards are computed against."""
        population = value if isinstance(value, str) else (value[0] if value else "native")
        allowed = {"native", *SUPERPOPULATIONS}
        if population not in allowed:
            population = "native"
        self.trait_dashboard_population = population
        if population == "native":
            self.trait_percentile_source = "native"
        else:
            self.trait_percentile_source = "selected"
            self.selected_ancestry = population
        if self.prs_results:
            self.build_trait_summary()

    def _trait_dashboard_axes(self) -> tuple[str, str]:
        """Return ``(selected_ancestry, percentile_source)`` for card aggregation."""
        population = self.trait_dashboard_population
        if population == "native":
            return self.selected_ancestry, "native"
        return population, "selected"

    def set_compute_all_populations(self, value: bool) -> None:
        """Enable/disable percentile lookup for all available superpopulations."""
        self.compute_all_populations = bool(value)
        self.selected_reference_populations = list(SUPERPOPULATIONS) if self.compute_all_populations else []
        self._sync_reference_population_flags()
        if self.prs_results:
            self._build_prs_results_grid()

    def set_reference_population(self, code: str, value: bool) -> None:
        """Toggle a 1000G population as an explicit comparison population."""
        normalized = code.upper()
        if normalized not in SUPERPOPULATIONS:
            return
        selected = [sp for sp in self.selected_reference_populations if sp in SUPERPOPULATIONS]
        if value and normalized not in selected:
            selected.append(normalized)
        if not value:
            selected = [sp for sp in selected if sp != normalized]
        self.selected_reference_populations = selected
        self.compute_all_populations = len(selected) == len(SUPERPOPULATIONS)
        self._sync_reference_population_flags()
        if self.prs_results:
            self._build_prs_results_grid()

    def set_reference_population_AFR(self, value: bool) -> None:
        """Toggle African reference percentiles."""
        self.set_reference_population("AFR", value)

    def set_reference_population_AMR(self, value: bool) -> None:
        """Toggle American reference percentiles."""
        self.set_reference_population("AMR", value)

    def set_reference_population_EAS(self, value: bool) -> None:
        """Toggle East Asian reference percentiles."""
        self.set_reference_population("EAS", value)

    def set_reference_population_EUR(self, value: bool) -> None:
        """Toggle European reference percentiles."""
        self.set_reference_population("EUR", value)

    def set_reference_population_SAS(self, value: bool) -> None:
        """Toggle South Asian reference percentiles."""
        self.set_reference_population("SAS", value)

    def clear_reference_populations(self) -> None:
        """Show only the per-PRS native reference population."""
        self.selected_reference_populations = []
        self.compute_all_populations = False
        self._sync_reference_population_flags()
        if self.prs_results:
            self._build_prs_results_grid()

    def select_all_reference_populations(self) -> None:
        """Show every available 1000G superpopulation."""
        self.selected_reference_populations = list(SUPERPOPULATIONS)
        self.compute_all_populations = True
        self._sync_reference_population_flags()
        if self.prs_results:
            self._build_prs_results_grid()

    def _sync_reference_population_flags(self) -> None:
        """Keep checkbox booleans aligned with the selected comparison list."""
        selected = set(self.selected_reference_populations)
        self.show_reference_AFR = "AFR" in selected
        self.show_reference_AMR = "AMR" in selected
        self.show_reference_EAS = "EAS" in selected
        self.show_reference_EUR = "EUR" in selected
        self.show_reference_SAS = "SAS" in selected

    def set_show_all_risk_estimates(self, value: bool) -> None:
        """Toggle multi-method absolute risk estimate display."""
        self.show_all_risk_estimates = bool(value)
        if self.prs_results:
            self._build_prs_results_grid()

    def set_refresh_reference_cache_before_compute(self, value: bool) -> None:
        """Enable/disable pulling latest reference/audit sidecars before compute."""
        self.refresh_reference_cache_before_compute = bool(value)

    def _restoration_sample_labels(self) -> list[str]:
        """Sample tags used as restoration-cache keys (empty string if one genome)."""
        if len(self.prs_samples) > 1:
            return [str(sample.get("label") or "") for sample in self.prs_samples]
        return [""]

    def _restoration_cache(self) -> list[dict]:
        """Result rows for the currently selected recovered / unrestored mode."""
        if self.reference_restoration:
            return self.prs_results_restored
        return self.prs_results_unrestored

    def _store_restoration_cache(self, rows: list[dict]) -> None:
        """Persist the displayed rows into the active recovered / unrestored cache."""
        stored = list(rows)
        if self.reference_restoration:
            self.prs_results_restored = stored
        else:
            self.prs_results_unrestored = stored

    def _clear_restoration_caches(self) -> None:
        """Drop both recovered and unrestored session caches."""
        self.prs_results_unrestored = []
        self.prs_results_restored = []
        self._reuse_restoration_cache = False

    def _refresh_displayed_prs_results(self) -> None:
        """Rebuild the visible grid / trait summary from ``prs_results``."""
        self._build_prs_results_grid()
        self.low_match_warning = any(
            float(row.get("match_rate") or 0.0) < 10.0
            for row in self.prs_results
        )
        if self.prs_view_mode == "grouped" and self.prs_results:
            self.build_trait_summary()
        elif self.prs_results:
            self._auto_select_prs_chart()
        else:
            self.trait_summary_rows = []
            self.trait_summary_visible = False
            self._reset_selected_result()

    def set_reference_restoration(self, value: bool) -> Any:
        """Toggle WGS hom-ref recovery and switch caches, computing only on a miss."""
        wanted = bool(value)
        if wanted == self.reference_restoration:
            return
        self.reference_restoration = wanted
        cached = self._restoration_cache()
        self.prs_results = list(cached)
        self._refresh_displayed_prs_results()
        missing = missing_restoration_keys(
            cached,
            list(self.selected_pgs_ids),
            self._restoration_sample_labels(),
        )
        mode = "recovered" if wanted else "unrecovered"
        if not missing:
            self.status_message = f"Showing {mode} cached PRS results."  # type: ignore[attr-defined]
            return
        if not self.selected_pgs_ids or not (
            self.prs_genotypes_path or self._get_genotypes_lf() is not None
        ):
            self.status_message = (
                f"WGS recovery {'on' if wanted else 'off'}. "
                "Compute to score with this setting."
            )  # type: ignore[attr-defined]
            return
        self._reuse_restoration_cache = True
        self.status_message = (
            f"Computing {len(missing)} missing {mode} PRS result(s)..."
        )  # type: ignore[attr-defined]
        yield
        yield from self.compute_selected_prs()

    def set_percentile_basis(self, value: str | list[str]) -> None:
        """Choose which percentile leads: real people's or the calculated one. Recomputes nothing."""
        basis = PercentileBasis(value if isinstance(value, str) else value[0]).value
        if basis == self.percentile_basis:
            return
        self.percentile_basis = basis
        self.prs_results_restored = rows_on_basis(self.prs_results_restored, basis)
        self.prs_results_unrestored = rows_on_basis(self.prs_results_unrestored, basis)
        self.prs_results = rows_on_basis(self.prs_results, basis)
        if self.prs_results:
            self._refresh_displayed_prs_results()

    def set_include_harmonized(self, value: bool) -> Any:
        """Enable/disable including harmonized (cross-build) scores."""
        self.include_harmonized = bool(value)
        if self.compute_scores_loaded:
            yield from self.load_compute_scores()

    def set_prs_catalog_query(self, value: str) -> None:
        """Track the broad catalog search query used by the PRS selector."""
        self.prs_catalog_query = value

    def set_prs_genotypes_lf(self, lf: pl.LazyFrame) -> None:
        """Provide a pre-loaded genotypes LazyFrame for PRS computation.

        The LazyFrame is stored as-is (not mutated) so that callers who share
        it with other components (e.g. a genomic data grid) are not affected.
        Column normalization (``start`` → ``pos``, dropping ``end``) is applied
        lazily inside ``_get_genotypes_lf()`` on a copy.
        """
        self._prs_genotypes_lf = lf

    def load_genotypes(self, path: str) -> None:
        """Loose-coupling hook: feed normalized genotypes from any source.

        This is the contract a genotype **source** uses to push data into this
        consumer state.  The reference source is the VCF upload (``prs-ui``),
        but a host app (e.g. ``just-dna-lite``) can call this from any source
        -- a public genome, a consumer-array file, or a pre-normalized parquet
        -- without the mixin knowing anything about where the data came from.

        ``path`` is a normalized genotypes parquet (same schema as
        ``normalize_vcf()`` output).  Passing an empty string clears the source.
        Any previously computed results are reset so stale output is never shown
        against a new genome.
        """
        self.prs_genotypes_path = path
        if path and Path(path).exists():
            self._prs_genotypes_lf = read_genotypes(path)
            self.prs_samples = [
                {
                    "label": sample_label_from_path(path),
                    "path": path,
                    "color": sample_color(0),
                }
            ]
        else:
            self._prs_genotypes_lf = None
            self.prs_samples = []
        self.prs_results = []
        self.trait_summary_rows = []
        self.trait_summary_visible = False
        self.low_match_warning = False
        self._clear_restoration_caches()

    def load_samples(self, samples: list[dict]) -> None:
        """Loose-coupling hook: feed **multiple** normalized genotype samples.

        ``samples`` is a list of ``{"label": str, "path": str}`` dicts, one per
        genome, in display order.  Optional per-sample keys ``ancestry``,
        ``ancestry_confidence``, ``fine_population``, and ``fine_confidence``
        (from the source's ancestry autodetection) are carried into the
        registry for legend rendering.  Each entry gets a stable CLI-matching color
        (``just_prs.viz.SAMPLE_COLORS``).  The first sample also populates
        ``prs_genotypes_path`` so single-sample gating (selection readiness,
        embedder checks) keeps working unchanged.  An empty list clears the
        source.  Previously computed results are reset.  The majority detected
        superpopulation (if any) becomes ``selected_ancestry``.
        """
        registry: list[dict] = []
        for index, sample in enumerate(samples):
            path = str(sample.get("path") or "")
            if not path or not Path(path).exists():
                continue
            label = str(sample.get("label") or "") or sample_label_from_path(path)
            registry.append({
                "label": label,
                "path": path,
                "color": sample_color(index),
                "ancestry": str(sample.get("ancestry") or ""),
                "ancestry_confidence": float(sample.get("ancestry_confidence") or 0.0),
                "fine_population": str(sample.get("fine_population") or ""),
                "fine_confidence": float(sample.get("fine_confidence") or 0.0),
            })
        self.prs_samples = registry
        self.prs_genotypes_path = registry[0]["path"] if registry else ""
        self._prs_genotypes_lf = None
        self.prs_results = []
        self.trait_summary_rows = []
        self.trait_summary_visible = False
        self.low_match_warning = False
        self._clear_restoration_caches()
        detected = majority_detected_superpopulation(registry)
        if detected:
            self.selected_ancestry = detected

    @rx.var
    def is_multi_sample(self) -> bool:
        """True when more than one genotype sample is loaded."""
        return len(self.prs_samples) > 1

    @rx.var
    def sample_legend(self) -> list[dict]:
        """Sample chips (label + color + inferred ancestry) for legend rendering."""
        return [
            {
                "label": str(s.get("label") or ""),
                "color": str(s.get("color") or ""),
                "ancestry": _ancestry_chip_text(s),
            }
            for s in self.prs_samples
        ]

    def _sample_color_map(self) -> dict[str, str]:
        """``{label: color}`` from the sample registry (CLI palette order)."""
        return _sample_color_map(self.prs_samples)

    def _iter_sample_genotypes(self) -> list[tuple[str, str, pl.LazyFrame]]:
        """Resolve every loaded sample to ``(label, path, genotypes_lf)``.

        Single-sample runs (including host apps that injected a LazyFrame via
        ``set_prs_genotypes_lf``) yield one entry with an empty label so
        downstream rows carry no sample tag and rendering stays unchanged.
        """
        if len(self.prs_samples) > 1:
            resolved: list[tuple[str, str, pl.LazyFrame]] = []
            for sample in self.prs_samples:
                path = str(sample.get("path") or "")
                if not path or not Path(path).exists():
                    continue
                lf = _normalize_genotypes_lf(read_genotypes(path))
                resolved.append((str(sample.get("label") or ""), path, lf))
            return resolved
        lf = self._get_genotypes_lf()
        if lf is None:
            return []
        return [("", self.prs_genotypes_path, lf)]

    def _get_genotypes_lf(self) -> pl.LazyFrame | None:
        """Resolve genotypes: explicit LazyFrame first, then parquet path.

        Returns a normalized copy with ``pos`` column (renamed from ``start``
        if needed) and without ``end``.  The original LazyFrame stored by
        ``set_prs_genotypes_lf()`` is never modified.
        """
        if self._prs_genotypes_lf is not None:
            return _normalize_genotypes_lf(self._prs_genotypes_lf)
        if self.prs_genotypes_path and Path(self.prs_genotypes_path).exists():
            return _normalize_genotypes_lf(read_genotypes(self.prs_genotypes_path))
        return None

    def _quality_rank(self, label: str) -> int:
        """Map quality labels to sortable ranks for representative-row selection."""
        return {
            "High": 4,
            "Moderate": 3,
            "Low": 2,
            "Very Low": 1,
        }.get(label, 0)

    def _trait_outliers(self, values_by_id: dict[str, float]) -> tuple[list[str], str]:
        """Detect trait-level percentile outliers with small-sample safeguards."""
        return detect_trait_outliers(values_by_id)

    def _trait_overall_signal(
        self,
        median_pct: float | None,
        max_pct: float | None,
        spread: float | None,
        outlier_count: int,
        n_models: int,
    ) -> str:
        """Citizen-facing summary label for a grouped trait."""
        return trait_overall_signal(
            median_pct=median_pct,
            max_pct=max_pct,
            spread=spread,
            outlier_count=outlier_count,
            n_models=n_models,
        )

    def _trait_interpretation(
        self,
        trait: str,
        median_pct: float | None,
        mean_pct: float | None,
        max_pct: float | None,
        min_pct: float | None,
        spread: float | None,
        std_pct: float | None,
        n_models: int,
        overall_signal: str,
        consistency: str,
        best_risk: str,
        outliers: list[str],
        pct_by_id: dict[str, float],
    ) -> str:
        """Build citizen-friendly interpretation text for a trait summary.

        Written for a citizen scientist who may not understand why different PRS
        models give different numbers for the same trait.
        """
        parts: list[str] = []

        # --- What the percentile means ---
        if median_pct is not None:
            band = _percentile_summary(median_pct)
            parts.append(
                f"YOUR RESULT: Across {n_models} independent PRS scoring model(s) for "
                f"{trait}, your median percentile is {median_pct:.1f} out of 100. "
                f"{band}"
            )
        else:
            parts.append(
                f"{n_models} PRS model(s) were evaluated for {trait}, "
                "but no percentile could be computed (reference data may be missing)."
            )

        # --- Risk estimate ---
        if best_risk and not best_risk.startswith("N/A"):
            parts.append(
                f"ABSOLUTE RISK ESTIMATE: The median across the selected models estimates your "
                f"approximate absolute risk as {best_risk}. The population average in brackets says what is counted: "
                "the risk over a whole life, or the share of people who have or had the condition. "
                "This is a statistical estimate based on population data, not a personal diagnosis."
            )

        # --- Explain discrepancies between models ---
        if n_models > 1:
            parts.append(
                f"WHY DO {n_models} MODELS GIVE DIFFERENT NUMBERS? "
                "Each PRS model was built by a different research team using different "
                "genetic variants, sample sizes, and statistical methods. "
                "It is normal for models to disagree — this does not mean one is 'wrong'. "
                "The median percentile is the most robust single summary."
            )

            if spread is not None and spread >= 35:
                parts.append(
                    f"WIDE DISAGREEMENT: The models span a range of {spread:.0f} percentile points "
                    f"(from {min_pct:.1f} to {max_pct:.1f}). "
                    "This large spread means the genetic signal for this trait is captured "
                    "differently by each model. Possible reasons: (1) some models use fewer "
                    "variants and have lower coverage of your genotype; (2) models trained on "
                    "different ancestries transfer imperfectly; (3) the trait itself may be "
                    "genetically complex with many small contributions. "
                    "When models disagree this much, focus on the median and treat the "
                    "spread as a measure of uncertainty."
                )
            elif consistency == "Consistent":
                parts.append(
                    "GOOD AGREEMENT: The models agree closely with each other "
                    f"(std. dev. {std_pct:.1f} points). "
                    "When multiple independent models converge, confidence in the "
                    "result is higher."
                )
            elif consistency == "Some variation":
                parts.append(
                    "MODERATE AGREEMENT: The models show some variation but no extreme "
                    "disagreement. This is typical — the median percentile is still a "
                    "reasonable summary."
                )

            if outliers:
                parts.append(
                    f"OUTLIER MODELS: {', '.join(outliers)} deviate noticeably from the "
                    "other models. Common causes: lower model coverage (fewer of your markers "
                    "overlap with the model), different training ancestry, or a model that "
                    "captures a different genetic sub-signal. Check their model coverage and "
                    "quality label in the PRS results table above."
                )

        # --- How to read the chart ---
        parts.append(
            "HOW TO READ THE CHART: The bell curve shows where a 'typical' person falls "
            "(center of the curve). Each colored dot is one PRS model's percentile for you. "
            "The orange line marks the median across all models. "
            "Dots clustered together = models agree; dots spread out = models disagree. "
            "Dots in the right tail (above ~75th percentile) suggest above-average "
            "genetic predisposition for this trait."
        )

        # --- Standard caveat ---
        parts.append(
            "IMPORTANT: A PRS captures only inherited genetic variants. It does not "
            "account for lifestyle, environment, diet, medications, or family-specific "
            "factors. Most people with an elevated PRS never develop the condition, "
            "and many people with a low PRS do. This is a research tool for exploring "
            "your genetic data — not a medical test or diagnosis."
        )
        return "\n\n".join(parts)

    def build_trait_summary(
        self,
        large_chart_threshold: int = 4,
        large_chart_height: int = 400,
        large_chart_max_width: int = 1800,
    ) -> None:
        """Build and publish the summary for the current dashboard settings."""
        ancestry, source = self._trait_dashboard_axes()
        self._apply_trait_summary(*build_trait_summary_rows(
            [dict(row) for row in self.prs_results],
            self.trait_group_by, self.trait_model_scope, ancestry, source,
            samples=[dict(sample) for sample in self.prs_samples],
            sample_colors=self._sample_color_map(),
            genotypes_path=self.prs_genotypes_path,
            view_mode=self.prs_view_mode,
            selected_result_id=self.selected_result_id,
            large_chart_threshold=large_chart_threshold,
            large_chart_height=large_chart_height,
            large_chart_max_width=large_chart_max_width,
        ))

    def _apply_trait_summary(
        self, rows: list[dict], columns: list[dict], charts: dict[str, dict[str, Any]],
    ) -> None:
        """Publish a worker result while holding the state lock."""
        self.trait_summary_rows = rows
        self.trait_summary_columns = columns
        self.trait_summary_visible = bool(rows)
        if not rows:
            self.status_message = "Compute PRS results before building a trait summary."  # type: ignore[attr-defined]
            return
        self.status_message = f"Built trait summary for {len(rows)} trait(s)."  # type: ignore[attr-defined]
        # Reports contain visitor data. Only cache them under this summary's
        # private scope after the caller accepts the worker result.
        clear_cached_trait_charts()
        self._trait_chart_scope = uuid4().hex
        if charts:
            selected_id, payload = next(iter(charts.items()))
            self.selected_result_id = selected_id
            self.selected_result_info = payload["info"]
            chart = {key: payload[key] for key in ("spec", "html", "height")}
            store_cached_trait_chart(self._trait_chart_cache_key(_concise_trait_label(selected_id)), chart)
            self._apply_trait_chart_payload(chart)

    def _build_prs_results_grid(self) -> None:
        """Publish grid rows, columns and groups together."""
        self.prs_results_rows, self.prs_results_columns, self.prs_results_column_groups = build_results_grid(
            [dict(row) for row in self.prs_results],
            samples=[dict(sample) for sample in self.prs_samples],
            sample_colors=self._sample_color_map(),
            selected_ancestry=self.selected_ancestry,
            selected_reference_populations=list(self.selected_reference_populations),
            genome_build=self.genome_build,  # type: ignore[attr-defined]
            show_all_risk_estimates=self.show_all_risk_estimates,
        )

    def initialize_prs(self) -> Any:
        """Auto-load cleaned scores on first access."""
        if self._scores_initialized:
            return
        self._scores_initialized = True
        yield from self.load_compute_scores()

    def set_prs_genome_build(self, value: str) -> Any:
        """Set genome build and reload compute scores if already loaded."""
        self.genome_build = value  # type: ignore[attr-defined]
        if self.compute_scores_loaded:
            yield from self.load_compute_scores()

    async def prepare_prs_selectors(self, action: str, query: str = "") -> Any:
        """Wait off the event loop if a visitor arrives before warm-up finishes."""
        await asyncio.get_running_loop().run_in_executor(
            None, warm_prs_ui_caches, _catalog, (self.genome_build,), (self.include_harmonized,),
        )
        if action == "traits":
            yield type(self).load_traits()
        elif action == "preselect":
            yield type(self).filter_and_select_scores_by_query(query)
        elif action == "select":
            yield type(self).select_scores_by_query(query)
        else:
            yield type(self).load_compute_scores()

    def load_compute_scores(self) -> Any:
        """Load cleaned scores into the compute grid, filtered by genome build."""
        self.status_message = "Loading scores for selection..."  # type: ignore[attr-defined]
        yield
        if _needs_selector_warmup(_catalog, self.genome_build, self.include_harmonized):
            yield type(self).prepare_prs_selectors("scores")
            return
        frame = compute_scores_grid_frame(_catalog, self.genome_build, self.include_harmonized, self.prs_catalog_query)
        if self._selection_view_changed():
            self.selected_pgs_ids = []
        yield from self._load_score_frame(frame)
        self._sync_loaded_grid_selection(self.selected_pgs_ids)
        total = frame.height
        harmonized = frame["is_harmonized"].sum()
        self.status_message = f"Loaded {total} scores for {self.genome_build}"
        if harmonized:
            self.status_message += f" ({total - harmonized} native, {harmonized} harmonized)"

    def _selection_view(self) -> tuple[Any, ...]:
        """What the selectable rows depend on. A search is not part of it: it only narrows what is shown."""
        return self.genome_build, self.include_harmonized  # type: ignore[attr-defined]

    def _selection_view_changed(self) -> bool:
        """Whether the selection was made on another catalogue view, and so must be cleared. Records this one."""
        view = self._selection_view()
        changed = self._selected_in_view not in ((), view)  # () is before the first load
        self._selected_in_view = view
        return changed

    set_lazyframe = set_visitor_lazyframe

    def _load_score_frame(self, frame: pl.DataFrame) -> Any:
        self._compute_scores_lf = frame.lazy()
        self._grid_score_ids = frame["pgs_id"].to_list()
        self.compute_scores_loaded = True
        yield from self.set_lazyframe(
            self._compute_scores_lf,
            chunk_size=500,
            eager_value_options_row_limit=0,
            column_overrides=_compute_score_column_overrides(),
        )

    def apply_prs_catalog_query(self) -> Any:
        """Filter the PRS selector using the catalog-wide text search."""
        yield from self.load_compute_scores()

    def clear_prs_catalog_query(self) -> Any:
        """Clear the catalog-wide text search and reload all scores."""
        self.prs_catalog_query = ""
        yield from self.load_compute_scores()

    def handle_lf_grid_row_selection(self, model: dict) -> None:
        """Merge grid checkbox changes into the durable ``selected_pgs_ids``.

        Overrides ``LazyFrameGridMixin.handle_lf_grid_row_selection`` so that
        ``lazyframe_grid()`` automatically calls this without needing an
        explicit ``on_row_selection_model_change`` kwarg.

        ``selected_pgs_ids`` is the authoritative selection store. The MUI
        selection model, by contrast, is scoped to the rows currently loaded
        under the active filter/sort and is keyed by the positional
        ``__row_id__`` that is renumbered every time the filter or sort
        changes. Treating that model as the source of truth wipes selections
        made under a previous filter (the user's complaint). Instead, each
        event only updates the pgs_ids within the **currently loaded scope**
        and leaves out-of-scope selections (e.g. from a different trait
        filter) intact.

        Handles MUI DataGrid v8 selection model:
        - {type: "include", ids: [...]} -- only listed rows are selected
        - {type: "exclude", ids: [...]} -- all rows EXCEPT listed are selected
        - {type: "exclude", ids: []} -- all rows selected (header checkbox)
        """
        # The header checkbox stands for every match, not only the loaded rows.
        header = header_checkbox_click(
            self.lf_grid_rows, self.selected_pgs_ids, model, "pgs_id", self.lf_grid_row_count,  # type: ignore[attr-defined]
        )
        if header == "all":
            self.select_filtered_scores()
            return
        if header == "none":
            matching = set(self._matching_score_ids())
            self.selected_pgs_ids = [i for i in self.selected_pgs_ids if i not in matching]
            self._sync_loaded_grid_selection(self.selected_pgs_ids)
            self.status_message = f"Selected {len(self.selected_pgs_ids)} scores"  # type: ignore[attr-defined]
            return

        # Map the event onto the rows currently loaded in the grid. Only these
        # pgs_ids are "in scope" of this selection event; everything else stays
        # as-is so cross-filter selections survive.
        merged = merge_loaded_grid_selection(
            self.lf_grid_rows, self.selected_pgs_ids, model, "pgs_id"  # type: ignore[attr-defined]
        )
        self.selected_pgs_ids = merged
        self._sync_loaded_grid_selection(merged)
        self.status_message = f"Selected {len(merged)} scores"  # type: ignore[attr-defined]

    def handle_lf_grid_filter(self, filter_model: dict) -> Any:
        """Apply a server-side filter, then restore selection on the new view.

        The upstream handler reloads the grid rows (renumbering ``__row_id__``)
        but never touches the selection. Without re-syncing, MUI prunes the now
        non-existent selected row ids and the user's selection appears to
        vanish when the filter changes. ``selected_pgs_ids`` is durable, so we
        just re-project it onto the freshly loaded rows.
        """
        yield from LazyFrameGridMixin.handle_lf_grid_filter(self, filter_model)
        self._sync_loaded_grid_selection(self.selected_pgs_ids)

    def handle_lf_grid_sort(self, sort_model: list) -> Any:
        """Apply a server-side sort, then restore selection on the new view."""
        yield from LazyFrameGridMixin.handle_lf_grid_sort(self, with_tie_breakers(sort_model, "pgs_id"))
        self._sync_loaded_grid_selection(self.selected_pgs_ids)

    def clear_lf_grid_filters(self) -> Any:
        """Clear all grid filters, then restore selection on the new view."""
        yield from LazyFrameGridMixin.clear_lf_grid_filters(self)
        self._sync_loaded_grid_selection(self.selected_pgs_ids)

    def handle_lf_grid_scroll_end(self, params: dict) -> Any:
        """Load the next scroll chunk, then mark any selected rows as checked."""
        yield from LazyFrameGridMixin.handle_lf_grid_scroll_end(self, params)
        self._sync_loaded_grid_selection(self.selected_pgs_ids)

    def _matching_score_ids(self) -> list[str]:
        """Every PGS ID under the applied search and column filters, loaded or not."""
        lf = self._compute_scores_lf
        if lf is None:
            return []
        if self._lf_grid_filter and self._lf_grid_filter.get("items"):  # type: ignore[attr-defined]
            cache = _get_cache(self._lf_grid_cache_id) if self._lf_grid_cache_id else None  # type: ignore[attr-defined]
            lf = apply_filter_model(lf, self._lf_grid_filter, cache.schema if cache else None)  # type: ignore[attr-defined]
            return [str(i) for i in lf.select("pgs_id").collect()["pgs_id"]]
        return [str(i) for i in self._grid_score_ids]

    def select_filtered_scores(self) -> None:
        """Add PGS IDs matching the current grid filter to the selection.

        Additive (unions with the existing selection) so that selecting one
        trait's scores, changing the filter, and selecting another trait's
        scores accumulates instead of replacing the previous selection.
        """
        if self._compute_scores_lf is None:
            return
        merged = list(dict.fromkeys([*self.selected_pgs_ids, *self._matching_score_ids()]))
        added = len(merged) - len(self.selected_pgs_ids)
        self.selected_pgs_ids = merged
        self._sync_loaded_grid_selection(merged)
        self.status_message = (  # type: ignore[attr-defined]
            f"Added {added} score(s) to selection ({len(merged)} total)"
        )

    def deselect_all_scores(self) -> None:
        """Clear all selected PGS IDs."""
        self.selected_pgs_ids = []
        self.lf_grid_row_selection_model = {"type": "include", "ids": []}  # type: ignore[assignment]
        self.status_message = ""  # type: ignore[attr-defined]

    def select_scores_by_query(self, query: str) -> None:
        """Select all PGS IDs matching a text query in cleaned PGS metadata."""
        term = query.strip()
        if not term:
            self.deselect_all_scores()
            return
        if _needs_selector_warmup(_catalog, self.genome_build, self.include_harmonized):
            # Reflex accepts a returned event from non-generator handlers.
            return type(self).prepare_prs_selectors("select", term)  # type: ignore[return-value]
        frame = compute_scores_grid_frame(_catalog, self.genome_build, self.include_harmonized, term)
        self.selected_pgs_ids = sorted(set(frame["pgs_id"]))
        self._sync_loaded_grid_selection(self.selected_pgs_ids)
        self.status_message = (
            f"Preselected {len(self.selected_pgs_ids)} score(s) matching '{term}' "
            f"for {self.genome_build}"  # type: ignore[attr-defined]
        )

    def filter_and_select_scores_by_query(self, query: str) -> Any:
        """Filter the score grid to a query and select every matching PGS ID."""
        term = query.strip()
        if not term:
            self.deselect_all_scores()
            return

        if _needs_selector_warmup(_catalog, self.genome_build, self.include_harmonized):
            yield type(self).prepare_prs_selectors("preselect", term)
            return
        frame = compute_scores_grid_frame(_catalog, self.genome_build, self.include_harmonized, term)
        self._selection_view_changed()
        yield from self._load_score_frame(frame)
        self.selected_pgs_ids = sorted(set(frame["pgs_id"]))
        self._sync_loaded_grid_selection(self.selected_pgs_ids)
        self.status_message = (
            f"Filtered and preselected {len(self.selected_pgs_ids)} score(s) "
            f"matching '{term}' for {self.genome_build}"  # type: ignore[attr-defined]
        )

    def _sync_loaded_grid_selection(self, pgs_ids: list[str]) -> None:
        """Mark currently loaded grid rows as selected when their PGS IDs match."""
        self.lf_grid_row_selection_model = loaded_grid_selection_model(  # type: ignore[assignment]
            self.lf_grid_rows, pgs_ids, "pgs_id"  # type: ignore[attr-defined]
        )

    def compute_selected_prs(self) -> Any:
        """Compute PRS for all selected PGS IDs using available genotype data.

        Uses PRSCatalog for metadata lookup (no REST API calls) and for
        performance metrics from pre-downloaded bulk metadata.  Enrichment
        (quality, percentile, absolute risk, heritability) is delegated to
        ``enrich_prs_result()`` so it is shared with CLI and batch scripts.
        """
        if not self.selected_pgs_ids:
            self.status_message = "No PGS scores selected. Load and select scores above."  # type: ignore[attr-defined]
            return

        reuse_cached = bool(self._reuse_restoration_cache)
        self._reuse_restoration_cache = False
        cached_keys = (
            restoration_cache_keys(self._restoration_cache()) if reuse_cached else set()
        )

        sample_sources: list[tuple[str, str, pl.LazyFrame | None]] = list(
            self._iter_sample_genotypes()
        )
        if not sample_sources:
            sample_sources = [("", self.prs_genotypes_path or "", self._get_genotypes_lf())]
        color_map = self._sample_color_map()

        work_items = [
            (sample_label, sample_path, sample_genotypes, pgs_id)
            for sample_label, sample_path, sample_genotypes in sample_sources
            for pgs_id in self.selected_pgs_ids
            if (pgs_id, sample_label) not in cached_keys
        ]
        total = len(work_items)
        if total == 0:
            self.prs_results = list(self._restoration_cache())
            self._refresh_displayed_prs_results()
            mode = "recovered" if self.reference_restoration else "unrecovered"
            self.status_message = f"Showing {mode} cached PRS results."  # type: ignore[attr-defined]
            return

        self.prs_computing = True
        self.prs_progress = 0
        self.low_match_warning = False
        mode = "recovered" if self.reference_restoration else "unrecovered"
        self.status_message = f"Computing {total} {mode} PRS score(s)..."  # type: ignore[attr-defined]
        yield

        if self.refresh_reference_cache_before_compute:
            self.status_message = "Refreshing 1000G reference percentiles and audit sidecars..."  # type: ignore[attr-defined]
            yield
            _catalog.refresh_reference_cache(panel="1000g")
            clear_chart_caches()

        cache = Path(self.cache_dir) / "scores"  # type: ignore[attr-defined]
        results: list[dict] = []
        any_low_match = False

        best_perf_df = _catalog.best_performance().collect()

        harmonized_lookup: dict[str, bool] = {}
        original_build_lookup: dict[str, str] = {}
        publication_lookup: dict[str, dict[str, Any]] = {}
        if self._compute_scores_lf is not None:
            try:
                score_schema = self._compute_scores_lf.collect_schema().names()
                metadata_cols = [
                    col
                    for col in (
                        "pgp_id",
                        "pmid",
                        "doi",
                        "citation",
                        "publication_title",
                        "publication_journal",
                        "publication_date",
                        "publication_pmid",
                        "publication_doi",
                    )
                    if col in score_schema
                ]
                harm_df = (
                    self._compute_scores_lf
                    .filter(pl.col("pgs_id").is_in(self.selected_pgs_ids))
                    .select("pgs_id", "is_harmonized", "genome_build", *metadata_cols)
                    .collect()
                )
                for row in harm_df.iter_rows(named=True):
                    harmonized_lookup[row["pgs_id"]] = bool(row["is_harmonized"])
                    original_build_lookup[row["pgs_id"]] = str(row["genome_build"])
                    publication_lookup[row["pgs_id"]] = row
            except Exception:
                pass

        reference_universe = None
        if self.reference_restoration:
            self.status_message = "Loading reference-allele universe for WGS recovery..."  # type: ignore[attr-defined]
            yield
            reference_universe = _catalog.prepare_reference_universe(
                self.genome_build,  # type: ignore[attr-defined]
                reference_restoration=True,
            )

        # The published strand-flip table (#16), read once; None until it is published.
        strand_flips = _catalog.resolve_strand_flips(None, self.genome_build)  # type: ignore[attr-defined]

        step = 0
        for sample_label, sample_path, sample_genotypes, pgs_id in work_items:
            step += 1
            self.prs_progress = round(step / total * 100)
            sample_note = f" [{sample_label}]" if sample_label else ""
            self.status_message = f"Computing {step}/{total}: {pgs_id}{sample_note}..."  # type: ignore[attr-defined]
            yield

            info = _catalog.score_info_row(pgs_id)
            trait = str(info.get("trait_reported") or "") if info else ""
            trait = trait or None

            vcf_path = sample_path or ""
            result = lookup_precomputed_prs(
                pgs_id=pgs_id,
                genome_build=self.genome_build,  # type: ignore[attr-defined]
                vcf_path=vcf_path or None,
                genotypes_lf=sample_genotypes,
                genotypes_parquet=vcf_path if vcf_path.endswith(".parquet") else None,
                reference_restoration=bool(self.reference_restoration),
                cache_dir=Path(self.cache_dir),  # type: ignore[attr-defined]
                scores_cache=cache,
            )
            if result is None:
                if self.prs_engine == PRSEngine.DUCKDB.value:
                    result = compute_prs_duckdb(
                        vcf_path=vcf_path,
                        scoring_file=pgs_id,
                        genome_build=self.genome_build,  # type: ignore[attr-defined]
                        cache_dir=cache,
                        pgs_id=pgs_id,
                        trait_reported=trait,
                        genotypes_parquet=vcf_path if vcf_path else None,
                        genotypes_lf=sample_genotypes,
                        reference_restoration=bool(self.reference_restoration),
                        reference_universe=reference_universe,
                        strand_flips=strand_flips,
                    )
                else:
                    result = compute_prs(
                        vcf_path=vcf_path,
                        scoring_file=pgs_id,
                        genome_build=self.genome_build,  # type: ignore[attr-defined]
                        cache_dir=cache,
                        pgs_id=pgs_id,
                        trait_reported=trait,
                        genotypes_lf=sample_genotypes,
                        reference_restoration=bool(self.reference_restoration),
                        reference_universe=reference_universe,
                        strand_flips=strand_flips,
                    )

            native_ancestry = pgs_native_superpopulation(
                best_perf_df,
                pgs_id,
                fallback=self.selected_ancestry,
            )
            enrich = partial(
                enrich_prs_result,
                result,
                _catalog,
                best_perf_df,
                genome_build=self.genome_build,  # type: ignore[attr-defined]
                selected_ancestry=native_ancestry,
                compute_all_populations=True,
                is_harmonized=harmonized_lookup.get(pgs_id, False),
            )
            enriched = enrich(percentile_basis=self.percentile_basis)

            row = _enriched_to_row_dict(enriched)
            if enriched.percentile_reference_panel is not None and enriched.percentile_theoretical is not None:
                other = next(basis for basis in PercentileBasis if basis != self.percentile_basis)
                row = row_with_other_basis(row, _enriched_to_row_dict(enrich(percentile_basis=other)))
            if info:
                reported = str(info.get("trait_reported") or "")
                if reported:
                    row["trait_reported"] = reported
                    row["trait"] = reported
                row["trait_efo"] = str(info.get("trait_efo") or "")
            else:
                row["trait_efo"] = str(row.get("trait_efo") or "")
            row["original_genome_build"] = original_build_lookup.get(pgs_id, "")
            row["genome_file"] = _genome_file_label(sample_path or self.prs_genotypes_path)
            row["sample"] = sample_label
            row["sample_color"] = color_map.get(sample_label, "")
            row["reference_restoration"] = bool(self.reference_restoration)
            row.update(publication_lookup.get(pgs_id, {}))

            if result.match_rate < 0.1:
                any_low_match = True

            results.append(row)

        self.prs_results = _merge_prs_results(self.prs_results, results)
        self._store_restoration_cache(self.prs_results)
        self.prs_computing = False
        self.prs_progress = 100
        self.status_message = (
            f"Added/updated {len(results)} PRS result(s); "
            f"{len(self.prs_results)} total result(s)."
        )  # type: ignore[attr-defined]
        self._refresh_displayed_prs_results()

    def _reset_selected_result(self) -> None:
        """Clear the selected chart/report state."""
        self.selected_result_id = ""
        self.selected_result_sample = ""
        self.selected_result_spec = {}
        self.selected_result_html = ""
        self.selected_result_info = {}

    def clear_prs_results(self) -> None:
        """Clear all accumulated PRS results."""
        self.prs_results = []
        self.prs_results_rows = []
        self.prs_results_columns = []
        self.prs_results_column_groups = []
        self.trait_summary_rows = []
        self.trait_summary_visible = False
        self.low_match_warning = False
        clear_cached_trait_charts()
        self._reset_selected_result()
        self._clear_restoration_caches()
        self.status_message = "Cleared all PRS results."  # type: ignore[attr-defined]

    def remove_selected_result(self) -> None:
        """Remove the selected PRS result or selected trait group."""
        if not self.selected_result_id:
            self.status_message = "Select a result row before removing it."  # type: ignore[attr-defined]
            return

        removed_ids: set[str] = set()
        if self.prs_view_mode == "grouped":
            selected_trait = self.selected_result_id
            for trait_row in self.trait_summary_rows:
                trait = str(trait_row.get("trait") or "")
                if trait != selected_trait:
                    continue
                removed_ids = {
                    pgs_id.strip()
                    for pgs_id in str(trait_row.get("pgs_ids") or "").split(",")
                    if pgs_id.strip()
                }
                break
        else:
            removed_ids = {self.selected_result_id}

        if not removed_ids:
            self.status_message = "No matching result found to remove."  # type: ignore[attr-defined]
            return

        before = len(self.prs_results)
        self.prs_results = [
            row
            for row in self.prs_results
            if str(row.get("pgs_id") or "") not in removed_ids
        ]
        removed_count = before - len(self.prs_results)
        self._store_restoration_cache(self.prs_results)
        self._reset_selected_result()
        self._refresh_displayed_prs_results()
        self.status_message = (
            f"Removed {removed_count} PRS result(s); "
            f"{len(self.prs_results)} result(s) remain."
        )  # type: ignore[attr-defined]

    def download_prs_results_csv(self) -> Any:
        """Build a CSV from prs_results and trigger a browser download."""
        if not self.prs_results:
            return
        columns = [
            "pgs_id", "trait", "trait_reported", "trait_efo", "trait_efo_id", "is_harmonized", "score", "percentile", "absolute_risk",
            "percentile_method", "percentile_reference_panel", "percentile_theoretical",
            "percentile_reliable", "percentile_caveat", "weight_mass_coverage",
            "z_score", "reference_mean", "reference_std",
            "reference_panel_ancestry", "reference_panel",
            "synthetic_quality", "synthetic_quality_label", "quality_tier", "quality_tier_metric",
            "heritability", "heritability_detail",
            "auroc", "quality_label",
            "match_rate", "variants_matched", "variants_total",
            "variants_observed", "variants_assumed_hom_ref",
            "variants_unscorable_absent", "variants_no_call",
            "genotype_input_mode", "detected_genome_build", "build_mismatch",
            "reference_restoration",
            "effect_size", "classification", "ancestry",
            "pgp_id", "citation", "publication_title", "publication_journal",
            "publication_date", "publication_pmid", "publication_doi",
            "n_individuals", "summary",
            "all_population_percentiles",
            "pct_AFR", "pct_AMR", "pct_EAS", "pct_EUR", "pct_SAS",
            "reference_status",
            "reference_source",
            "reference_audit_status",
            "reference_audit_warning_count",
            "reference_audit_error_count",
            "reference_audit_issues",
            *SCORE_DIRECTION_COLUMNS,
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in self.prs_results:
            writer.writerow(row)
        return rx.download(data=buf.getvalue(), filename="prs_results.csv")

    def _result_by_pgs_id_and_sample(self, pgs_id: str, sample: str) -> dict | None:
        """Resolve a result row, preferring the clicked sample in multi-genome mode."""
        if sample:
            for row in self.prs_results:
                if row.get("pgs_id") == pgs_id and str(row.get("sample") or "") == sample:
                    return row
        return self._result_by_pgs_id(pgs_id)

    def _genotype_path_for_selected(self) -> str:
        """Normalized parquet for the selected result's sample."""
        sample = self.selected_result_sample
        if sample:
            for entry in self.prs_samples:
                if str(entry.get("label") or "") != sample:
                    continue
                path = str(entry.get("path") or "")
                if path:
                    return path
        return self.prs_genotypes_path

    def _run_extract_prs_contributions(
        self,
        vcf_path: str,
        pgs_id: str,
        genotypes_parquet: str | None,
        top_n: int | None,
        output: Path,
    ) -> Any:
        """Hook for host apps: extract only. Never used by score computation."""
        return extract_prs_contributions(
            vcf_path=vcf_path,
            scoring_file=pgs_id,
            genome_build=self.genome_build,  # type: ignore[attr-defined]
            cache_dir=Path(self.cache_dir) / "scores",  # type: ignore[attr-defined]
            pgs_id=pgs_id,
            genotypes_parquet=genotypes_parquet,
            reference_restoration=bool(self.reference_restoration),
            top_n=top_n,
            output=output,
            strand_flips=_catalog.resolve_strand_flips(None, self.genome_build),  # type: ignore[attr-defined]
        )

    def _extract_selected_contributions(self) -> Path | None:
        """Extract variants for the selected catalog score or result. Does not score."""
        pgs_id = resolve_extract_pgs_id(self.selected_result_id, self.selected_pgs_ids)
        if self.prs_view_mode != "individual" or not pgs_id:
            self.status_message = (  # type: ignore[attr-defined]
                "Select a score in the catalog to extract its variants."
            )
            return None
        geno_path = self._genotype_path_for_selected()
        if not geno_path or not Path(geno_path).exists():
            self.status_message = (  # type: ignore[attr-defined]
                "No normalized genome is available for this extract."
            )
            return None
        top_n = extract_top_n_or_none(self.contribution_top_n)
        stem = contributions_download_stem(
            pgs_id,
            self.selected_result_sample,
            self.contribution_top_n,
        )
        output = Path(tempfile.mkdtemp(prefix="prs-contributions-")) / f"{stem}.parquet"
        self.status_message = (  # type: ignore[attr-defined]
            f"Extracting this sample's top-{self.contribution_top_n or 'all'} "
            f"contributors for {pgs_id} (score is unchanged)..."
        )
        self._run_extract_prs_contributions(
            vcf_path=geno_path,
            pgs_id=pgs_id,
            genotypes_parquet=geno_path,
            top_n=top_n,
            output=output,
        )
        return output

    def download_selected_contributions_parquet(self) -> Any:
        """Download extract-only top-N variants as parquet. Does not change the PRS."""
        path = self._extract_selected_contributions()
        if path is None:
            return
        return rx.download(data=path.read_bytes(), filename=path.name)

    def download_selected_contributions_csv(self) -> Any:
        """Download the same extract-only top-N table as CSV."""
        path = self._extract_selected_contributions()
        if path is None:
            return
        csv_name = path.with_suffix(".csv").name
        return rx.download(data=pl.read_parquet(path).write_csv(), filename=csv_name)

    def download_selected_distribution_png(self) -> Any:
        """Trigger a browser PNG download of the open distribution chart or report."""
        if not self.selected_result_id:
            return
        filename = f"{_safe_download_stem(self.selected_result_id)}_distribution.png"
        return rx.call_script(f"window.__prsDownloadDistributionPng({filename!r})")

    # ------------------------------------------------------------------
    # Chart selection (Altair / Vega-Lite)
    # ------------------------------------------------------------------

    def _trait_chart_cache_key(self, trait: str) -> str:
        return self._trait_chart_scope + trait_chart_cache_key(
            trait,
            self.trait_model_scope,
            self.trait_dashboard_population,
            self.trait_group_by,
        )

    def _result_by_pgs_id(self, pgs_id: str) -> dict | None:
        for r in self.prs_results:
            if r.get("pgs_id") == pgs_id:
                return r
        return None

    def _results_for_pgs_id(self, pgs_id: str) -> list[dict]:
        """All result rows for a PGS ID (one per sample in multi-sample mode)."""
        return [r for r in self.prs_results if r.get("pgs_id") == pgs_id]

    def _build_result_info(self, result: dict) -> dict:
        """Build the info panel dict for a selected result."""
        pgs_id = result.get("pgs_id", "")
        info: dict[str, Any] = {
            "pgs_id": pgs_id,
            "trait": result.get("trait_reported") or result.get("trait", ""),
            "trait_reported": result.get("trait_reported") or result.get("trait", ""),
            "trait_efo": result.get("trait_efo", ""),
            "score": result.get("score"),
            "percentile": result.get("percentile"),
            "percentile_method": result.get("percentile_method", ""),
            "quality_label": result.get("quality_label", ""),
            "match_rate": result.get("match_rate"),
            "variants_matched": result.get("variants_matched"),
            "variants_total": result.get("variants_total"),
            "ancestry": result.get("ancestry", ""),
            "effect_size": result.get("effect_size", ""),
            "classification": result.get("classification", ""),
            "summary": result.get("summary", ""),
            "chart_note": _chart_note(result),
            "absolute_risk_percent": result.get("absolute_risk_percent"),
            "population_average_percent": result.get("population_average_percent"),
            "risk_ratio_value": result.get("risk_ratio_value"),
            "heritability": result.get("heritability"),
            "heritability_detail": result.get("heritability_detail", ""),
            "reference_status": result.get("reference_status", ""),
            "is_harmonized": result.get("is_harmonized", False),
        }
        return info

    def _generate_chart_spec(
        self, pgs_id: str, result: dict, mode: str = "single"
    ) -> dict:
        """Generate a Vega-Lite spec dict for a single PRS result."""
        dist_df = _chart_distributions(_catalog)
        if dist_df is None or dist_df.height == 0:
            return _generate_default_spec()

        user_score: float | None = None
        raw_score = result.get("score")
        if raw_score is not None:
            try:
                user_score = float(raw_score)
            except (ValueError, TypeError):
                pass

        # Multi-sample: one colored score marker per sample, CLI-style.
        multi_user_scores: dict[str, float] | None = None
        if self.is_multi_sample:
            scores_by_sample: dict[str, float] = {}
            for row in self._results_for_pgs_id(pgs_id):
                label = _result_sample(row)
                score_raw = row.get("score")
                if not label or score_raw is None:
                    continue
                try:
                    scores_by_sample[label] = float(score_raw)
                except (ValueError, TypeError):
                    continue
            if len(scores_by_sample) > 1:
                multi_user_scores = scores_by_sample
                user_score = None

        ancestry = self.selected_ancestry  # type: ignore[attr-defined]

        try:
            if mode == "multi":
                chart = plot_prs_multi_ancestry(
                    pgs_id,
                    dist_df,
                    user_score=user_score,
                    width=560,
                    height=300,
                )
            else:
                chart = plot_prs_bell_curve(
                    pgs_id,
                    dist_df,
                    user_score=user_score,
                    ancestry=ancestry,
                    width=560,
                    height=300,
                    multi_user_scores=multi_user_scores,
                )
            return _set_container_width(chart.to_dict())
        except Exception:
            import traceback
            traceback.print_exc()
            return _generate_default_spec()

    def _build_trait_chart_payload(self, trait_display: str) -> dict[str, Any]:
        """Build a trait Vega spec + HTML report without touching the open chart."""
        ancestry, source = self._trait_dashboard_axes()
        return _render_trait_chart(
            trait_display, self._trait_row_for_display(trait_display), self.prs_results,
            catalog=_catalog, ancestry=ancestry, percentile_source=source,
            model_scope=self.trait_model_scope, multi=self.is_multi_sample,
            genotypes_path=self.prs_genotypes_path,
        )

    def _cached_trait_chart_payload(self, trait_display: str) -> dict[str, Any]:
        """Return a rendered trait report, building it only on the first view."""
        key = self._trait_chart_cache_key(_concise_trait_label(trait_display))
        cached = get_cached_trait_chart(key)
        if cached is not None:
            return cached
        return store_cached_trait_chart(key, self._build_trait_chart_payload(trait_display))

    def _apply_trait_chart_payload(self, payload: dict[str, Any]) -> None:
        self.selected_result_spec = payload["spec"]
        self.selected_result_html = str(payload.get("html") or "")
        self.selected_result_html_height = str(payload.get("height") or "900px")

    def _generate_trait_chart_spec(self, trait_display: str) -> dict:
        """Apply the cached (or freshly built) Vega-Lite spec for a trait group."""
        payload = self._cached_trait_chart_payload(trait_display)
        self._apply_trait_chart_payload(payload)
        return payload["spec"]

    @staticmethod
    def _extract_row_field(event: dict, field: str) -> str:
        """Extract a field from a MUI DataGrid on_row_click event.

        MUI passes ``{id, row: {field: value, ...}, ...}`` — the actual
        row data lives under the ``"row"`` key.
        """
        row_data = event.get("row") or event
        return str(row_data.get(field, "") or "")

    def select_prs_result(self, event: dict) -> None:
        """Handle row click on the PRS results table — generate chart for the selected result."""
        pgs_id = self._extract_row_field(event, "pgs_id")
        sample = self._extract_row_field(event, "sample")
        if not pgs_id:
            return

        result = self._result_by_pgs_id_and_sample(pgs_id, sample)
        if result is None:
            return

        self.selected_result_id = pgs_id
        self.selected_result_sample = str(result.get("sample") or sample or "")
        self.selected_result_info = self._build_result_info(result)
        self.selected_result_html = ""
        self.selected_result_spec = self._generate_chart_spec(
            pgs_id, result, mode=self.chart_mode,
        )

    def _trait_row_for_display(self, trait_display: str) -> dict[str, Any] | None:
        return _trait_row_for_display(self.trait_summary_rows, trait_display)

    def _apply_trait_result_info(self, trait: str, trait_row: dict[str, Any] | None) -> None:
        """Keep selected-trait metadata in state for chart rebuilds."""
        self.selected_result_info = _trait_result_info(trait, trait_row)

    def select_trait_result(self, event: dict) -> None:
        """Handle row click on the trait summary table — show the cached trait chart."""
        raw_trait = self._extract_row_field(event, "trait")
        if not raw_trait:
            return

        trait = _concise_trait_label(raw_trait)
        self.selected_result_id = trait
        self._apply_trait_result_info(trait, self._trait_row_for_display(raw_trait))
        self._generate_trait_chart_spec(trait)

    def _auto_select_prs_chart(self) -> None:
        """Render a result chart right after compute (individual mode).

        Keeps the currently selected PGS ID when it still has a result row;
        otherwise opens the first computed result.
        """
        if self.prs_view_mode == "grouped" or not self.prs_results:
            return
        current = self.selected_result_id
        current_sample = self.selected_result_sample
        if current and self._result_by_pgs_id_and_sample(current, current_sample) is not None:
            self.select_prs_result({"row": {"pgs_id": current, "sample": current_sample}})
            return
        first = self.prs_results[0]
        pgs_id = str(first.get("pgs_id") or "")
        if pgs_id:
            self.select_prs_result({
                "row": {"pgs_id": pgs_id, "sample": str(first.get("sample") or "")},
            })

    def set_chart_mode(self, mode: str | list[str]) -> None:
        """Toggle between single-ancestry and multi-ancestry chart view."""
        self.chart_mode = mode if isinstance(mode, str) else (mode[0] if mode else "single")
        if not self.selected_result_id or not self.prs_results:
            return
        result = self._result_by_pgs_id_and_sample(
            self.selected_result_id, self.selected_result_sample,
        )
        if result is not None:
            self.selected_result_html = ""
            self.selected_result_spec = self._generate_chart_spec(
                self.selected_result_id, result, mode=mode,
            )

