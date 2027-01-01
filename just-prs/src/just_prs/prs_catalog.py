"""PRSCatalog: high-level class for PGS Catalog search, PRS computation, and percentile estimation.

Uses bulk FTP metadata (cleaned via cleanup pipeline) instead of per-score REST API calls,
giving instant access to score metadata and performance metrics for the entire catalog.

Cleaned parquets are persisted locally and can be synced to/from HuggingFace.
Loading priority: local cleaned parquet -> HF pull -> raw FTP download + cleanup.
"""

import asyncio
import filecmp
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock, Thread
from typing import Any, cast

import polars as pl
from eliot import log_message, start_action

from just_prs.cleanup import (
    best_performance_per_score,
    clean_performance_metrics,
    clean_publications,
    clean_score_development_samples,
    clean_scores,
)
from just_prs.ftp import download_metadata_sheet, _atomic_write_parquet
from just_prs.hf import (
    CURATION_FILES,
    distributions_by_sex_filename,
    distributions_filename,
    pull_ancestry_model,
    pull_catalog_scoring_flags,
    pull_chip_coverage,
    needs_pull,
    pull_cleaned_parquets,
    pull_curation_tables,
    pull_reference_distributions,
    pull_reference_distributions_by_sex,
    published_cleaned_metadata_time,
)
from just_prs.karyotype import XChromosomeCoding, reference_curve_sex
from just_prs.models import (
    AncestryConsensus, AncestryInference, SampleAncestry,
    AbsoluteRisk,
    AbsoluteRiskBundle,
    AbsoluteRiskStatus,
    PercentileMethod,
    PercentileResult,
    PerformanceInfo,
    PRSResult,
)
from just_prs.ontology import (
    TraitMetadataIndex,
    add_icd_aliases,
    cached_trait_xrefs,
    enrich_with_trait_aliases,
    icd10_to_efo_map,
    requested_icd_aliases,
    names_several_traits,
    normalize_trait_id,
    trait_iri,
)
from just_prs.prs import (
    ReferenceUniverse,
    RestorationScope,
    ScoringContract,
    check_scoring_contract,
    compute_prs,
    prepare_reference_universe,
    strict_coverage_is_full,
)
from just_prs.quantile_bracket import QuantileBracket, quantile_bracket
from just_prs.strand import StrandFlips
from just_prs.sample_scores import (
    PrecomputedPolicy,
    lookup_precomputed_prs,
    resolve_official_prs,
)
from just_prs.reference import reference_distribution_audit_issues
from just_prs.score_direction import SCORE_DIRECTION_COLUMNS, score_direction_table
from just_prs.scoring import DEFAULT_CACHE_DIR, resolve_cache_dir

logger = logging.getLogger(__name__)

_HARMONIZABLE_BUILDS: dict[str, set[str]] = {
    "GRCh38": {"GRCh37", "GRCh36", "NR"},
    "GRCh37": {"GRCh38", "GRCh36", "NR"},
}

_PUBLICATIONS_REQUIRED_COLUMNS = {"pgp_id"}

# Cleaned development-ancestry parquet (F19/F21: per-score development ancestry +
# dev sample size from the score_development_samples sheet, keyed by pgs_id).
DEV_ANCESTRY_FILE = "score_development_ancestry.parquet"
_DEV_ANCESTRY_REQUIRED_COLUMNS = {"pgs_id", "dev_ancestry_broad", "dev_ancestry_distribution"}
# Lean development-ancestry columns joined into the wide scores sheet.
_DEV_ANCESTRY_SCORES_COLS = ["pgs_id", "dev_ancestry_broad", "dev_sample_size", "dev_is_multi_ancestry"]

# Curated score directions (AGENTS.md "Consuming curated directions", rule 1).
# PRS_CURATION_DIR reads a local `prs curation build` output instead of the HF copy;
# PRS_CURATION_MAX_AGE_HOURS re-pulls an older HF copy (0 = once per catalog instance).
CURATION_DIR_ENV = "PRS_CURATION_DIR"
CURATION_MAX_AGE_ENV = "PRS_CURATION_MAX_AGE_HOURS"
DEFAULT_CURATION_MAX_AGE_HOURS = 24.0
# Written on every pull attempt, so an offline host waits a full max-age before retrying.
_CURATION_PULL_STAMP = ".pulled_at"


def _curation_max_age_hours() -> float:
    raw = os.environ.get(CURATION_MAX_AGE_ENV, "").strip()
    if not raw:
        return DEFAULT_CURATION_MAX_AGE_HOURS
    try:
        return max(0.0, float(raw))
    except ValueError:
        logger.warning("Ignoring %s=%r (not a number)", CURATION_MAX_AGE_ENV, raw)
        return DEFAULT_CURATION_MAX_AGE_HOURS


# Cleaned catalog metadata (scores/performance/...): an installed catalog asks HF at
# most once per PRS_CATALOG_MAX_AGE_HOURS whether the published list is newer than its
# own copy, and pulls it if so (0 = ask at every catalog load). A local copy newer than
# the published one (a pipeline host's own build) is never replaced.
CATALOG_MAX_AGE_ENV = "PRS_CATALOG_MAX_AGE_HOURS"
DEFAULT_CATALOG_MAX_AGE_HOURS = 24.0
# Touched on every check, so an offline host waits a full max-age before asking again.
_CATALOG_CHECK_STAMP = ".catalog_checked_at"
_CORE_CLEANED_FILES = ("scores.parquet", "performance.parquet", "best_performance.parquet")


def _catalog_max_age_hours() -> float:
    raw = os.environ.get(CATALOG_MAX_AGE_ENV, "").strip()
    if not raw:
        return DEFAULT_CATALOG_MAX_AGE_HOURS
    try:
        return max(0.0, float(raw))
    except ValueError:
        logger.warning("Ignoring %s=%r (not a number)", CATALOG_MAX_AGE_ENV, raw)
        return DEFAULT_CATALOG_MAX_AGE_HOURS


# Genome build each ancestry-panel model is built in (samples are lifted to it at inference).
# The 1000G/HGDP models are GRCh38; the AADR Human Origins panel is GRCh37 (hg19).
_ANCESTRY_PANEL_BUILD: dict[str, str] = {"aadr_ho": "GRCh37"}

# Below this weight-mass coverage (C_wt), a percentile is treated as a likely
# low-coverage artifact rather than an authoritative population position.
MIN_RELIABLE_WEIGHT_MASS_COVERAGE: float = 0.20

# PGS Catalog "Broad Ancestry Category" -> 1000G super-population code, for the
# ancestry-coherence verdict. Admixed/unspecified labels map to None (ambiguous, no veto).
_PGS_BROAD_TO_SUPERPOP: dict[str, str] = {
    "European": "EUR",
    "East Asian": "EAS",
    "South Asian": "SAS",
    "African American or Afro-Caribbean": "AFR",
    "Sub-Saharan African": "AFR",
    "African unspecified": "AFR",
    "Hispanic or Latin American": "AMR",
    "Native American": "AMR",
}


def _compute_only(*, compute: Callable[[], PRSResult], **_: object) -> PRSResult:
    """``resolve_official_prs`` for a strict call: compute, never look anything up."""
    result = compute()
    if result.computation_source is None:
        result.computation_source = "computed"
    return result


def _broad_to_superpop(label: str | None) -> str | None:
    """Map a PGS broad-ancestry label (possibly comma-joined/admixed) to a super-pop.

    Returns None when the label is missing, multi-ancestry, or not confidently mappable
    (so the coherence verdict abstains rather than guesses).
    """
    if not label:
        return None
    parts = [p.strip() for p in label.split(",") if p.strip()]
    if len(parts) != 1:
        return None  # admixed / multi-category -> ambiguous
    return _PGS_BROAD_TO_SUPERPOP.get(parts[0])


def _performance_info_from_row(row: dict[str, object]) -> PerformanceInfo:
    """Build a lightweight PerformanceInfo from a cleaned best_performance row.

    Populates effect sizes (OR/HR/Beta) and classification metrics (AUROC/C-index)
    from the flattened numeric columns produced by the cleanup pipeline.
    """
    from just_prs.models import EffectSizeInfo

    def _eff(prefix: str, short: str) -> EffectSizeInfo | None:
        est = row.get(f"{prefix}_estimate")
        if est is None:
            return None
        return EffectSizeInfo(
            name_short=short,
            estimate=float(est),  # type: ignore[arg-type]
            ci_lower=row.get(f"{prefix}_ci_lower"),  # type: ignore[arg-type]
            ci_upper=row.get(f"{prefix}_ci_upper"),  # type: ignore[arg-type]
            se=row.get(f"{prefix}_se"),  # type: ignore[arg-type]
        )

    effect_sizes = [e for e in (_eff("or", "OR"), _eff("hr", "HR"), _eff("beta", "Beta")) if e]
    class_acc = [e for e in (_eff("auroc", "AUROC"), _eff("cindex", "C-index")) if e]
    n_ind = row.get("n_individuals")
    return PerformanceInfo(
        ppm_id=str(row.get("ppm_id") or ""),
        effect_sizes=effect_sizes,
        class_acc=class_acc,
        sample_number=int(n_ind) if n_ind is not None else None,  # type: ignore[arg-type]
        ancestry_broad=row.get("ancestry_broad"),  # type: ignore[arg-type]
    )


# Dependencies of the immutable projections shared with prs-ui.
_UI_GRIDS = {"ui_scores", "ui_traits", "ui_ready"}
_SELECTORS = _UI_GRIDS | {"scores", "search_terms", "search_text"}
_CLEANED = _SELECTORS | {
    "metadata", "best_performance", "publications", "risk_traits", "risk_effects", "risk_publications",
    "local_risk", "alias_warmup",
}


def _file_version(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _changed_files(staging: Path, directory: Path) -> list[Path]:
    """Compare outside the publication lock. HF may return an unchanged snapshot."""
    return [
        path for path in staging.iterdir() if path.is_file()
        and (not (directory / path.name).exists() or not filecmp.cmp(path, directory / path.name, shallow=False))
    ]


class PRSCatalog:
    """High-level interface for PGS Catalog data, PRS computation, and percentile estimation.

    Lazily downloads and caches bulk FTP metadata on first access, then exposes
    cleaned LazyFrames for scores and performance metrics. Provides search,
    PRS computation, and percentile estimation without per-score REST API calls.

    Cleaned parquets are persisted locally under metadata_dir. When they are
    missing, the catalog first attempts to pull them from HuggingFace, and
    falls back to downloading raw CSVs from EBI FTP + running the cleanup pipeline.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir or resolve_cache_dir()
        self._cache_lock = RLock()
        self._versions: dict[Path, tuple[int, int, int] | None] = {}
        self._pending: dict[tuple[object, ...], Future[Any]] = {}
        self._curation_refreshing = False
        self._derived: dict[tuple[object, ...], object] = {}
        self._scores_lf: pl.LazyFrame | None = None
        self._perf_lf: pl.LazyFrame | None = None
        self._best_perf_lf: pl.LazyFrame | None = None
        self._publications_lf: pl.LazyFrame | None = None
        self._dev_ancestry_lf: pl.LazyFrame | None = None
        self._quality_lf: pl.LazyFrame | None = None
        self._chip_coverage_lf: pl.LazyFrame | None = None
        self._chip_coverage_loaded = False
        self._curation_checked_at: float | None = None
        self._catalog_checked_at: float | None = None
        self._catalog_refreshing = False
        self._catalog_refresh_thread: Thread | None = None
        self._loaded_scores_version: tuple[int, int, int] | None = None
        self._catalog_flags_lf: pl.LazyFrame | None = None
        self._catalog_flags_loaded = False
        self._prevalence_lf: pl.LazyFrame | None = None
        self._heritability_lf: pl.LazyFrame | None = None
        self._ref_dist_cache: dict[str, pl.LazyFrame] = {}
        self._ref_dist_by_sex_cache: dict[str, pl.LazyFrame | None] = {}
        self._ref_dist_refresh_attempted: set[str] = set()
        self._ref_dist_source: dict[str, str] = {}
        self._strand_flips_checked: set[str] = set()
        self._panel_rows_checked: set[str] = set()

    def __getstate__(self) -> dict[str, Path]:
        """Send configuration only. Locks, scans and materialized data are process-local."""
        return {"_cache_dir": self._cache_dir}

    def __setstate__(self, state: dict[str, Path]) -> None:
        PRSCatalog.__init__(self, cache_dir=state["_cache_dir"])

    def _cached[T](
        self, key: tuple[object, ...], build: Callable[[], T], *, retain: bool = True,
    ) -> T:
        """One producer per key. Neither building nor waiting holds the publication lock.

        Downloads use separate keys from local projections. A page can always read
        the previous snapshot while a refresh is in flight.
        """
        try:
            return cast(T, self._derived[key])
        except KeyError:
            pass
        with self._cache_lock:
            if key in self._derived:
                return cast(T, self._derived[key])
            pending = self._pending.get(key)
            if pending is None:
                future: Future[T] = Future()
                self._pending[key] = future
        if pending is not None:
            return pending.result()
        try:
            value = build()
        except BaseException as exc:
            future.set_exception(exc)
            raise
        else:
            with self._cache_lock:
                # A refresh can detach an in-flight build. Its existing readers
                # may finish, but the old result must never repopulate the cache.
                if retain and self._pending.get(key) is future:
                    self._derived[key] = value
            future.set_result(value)
            return value
        finally:
            with self._cache_lock:
                if self._pending.get(key) is future:
                    del self._pending[key]

    def _invalidate_derived(self, families: set[str] | None = None) -> None:
        """Detach only affected snapshots and their unfinished producers."""
        with self._cache_lock:
            if families is None:
                self._prevalence_lf = None
                self._heritability_lf = None
                self._versions.clear()
                self._derived = {}
                self._pending = {}
                return
            self._derived = {k: v for k, v in self._derived.items() if k[0] not in families}
            self._pending = {k: v for k, v in self._pending.items() if k[0] not in families}

    def _track_local_file(self, path: Path) -> None:
        with self._cache_lock:
            self._versions[path] = _file_version(path)

    def _check_replaced_files(self) -> None:
        """A host can replace local tables before explicitly requesting a refresh."""
        with self._cache_lock:
            for path, previous in list(self._versions.items()):
                current = _file_version(path)
                if current == previous:
                    continue
                self._versions[path] = current
                if path.name == "1000g_distribution_quality_issues.parquet":
                    self._invalidate_derived(_UI_GRIDS | {"ui_audit", "ui_distributions"})
                    self._ref_dist_cache.pop("1000g", None)
                    self._ref_dist_by_sex_cache.pop("1000g", None)
                else:
                    name = path.stem.removeprefix("trait_")
                    if name == "prevalence":
                        self._prevalence_lf = None
                    else:
                        self._heritability_lf = None
                    for cache in (self._derived, self._pending):
                        for key in list(cache):
                            if key[0] in {"risk", "risk_aliases", "icd_alias"} and key[1] == name:
                                del cache[key]

    def warm_ui_caches(
        self,
        genome_builds: tuple[str, ...] = ("GRCh38",),
        include_harmonized: tuple[bool, ...] = (True, False),
    ) -> None:
        """Materialize shared selector data in a worker before serving visitors."""
        self.score_directions()
        self._search_text()
        for build in genome_builds:
            for harmonized in include_harmonized:
                self.scores(build, harmonized)

        # A selector-only deployment need not download risk metadata. If a
        # dashboard already has the tables, prepare its indexes in this worker.
        if (self.metadata_dir / "trait_prevalence.parquet").is_file():
            self._cached(("risk_traits",), self._build_risk_traits)
            self._cached(("risk_effects",), self._risk_effects)
            self._cached(("risk_publications",), self._risk_publications)
            for name in ("prevalence", "heritability"):
                if (self.metadata_dir / f"trait_{name}.parquet").is_file():
                    self._risk_table(name, allow_network=False)
                    self._cached(("risk_aliases", name), lambda: self._build_risk_aliases(name))

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    @property
    def metadata_dir(self) -> Path:
        return self._cache_dir / "metadata"

    @property
    def raw_metadata_dir(self) -> Path:
        """Directory for raw (uncleaned) FTP parquet cache."""
        return self._cache_dir / "metadata" / "raw"

    def _has_cleaned_parquets(self) -> bool:
        """Check whether cleaned parquet files exist locally.

        Requires the 3 core files; publications.parquet is optional for
        backward compatibility with older caches.
        """
        return all((self.metadata_dir / f).exists() for f in _CORE_CLEANED_FILES)

    def _catalog_check_due(self) -> bool:
        stamp = self.metadata_dir / _CATALOG_CHECK_STAMP
        if not stamp.exists():
            return True
        self._catalog_checked_at = stamp.stat().st_mtime
        age = _catalog_max_age_hours()
        return age == 0 or (time.time() - self._catalog_checked_at) / 3600.0 >= age

    def _refresh_cleaned_parquets_if_newer(self) -> bool:
        """Pull the published cleaned metadata when it is newer than the local copy.

        Called at catalog load, and by a running catalog's background check
        (``_check_catalog_age``). Every failure keeps the local copy. Returns
        True when the local files were replaced.
        """
        if not self._catalog_check_due():
            return False
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        (self.metadata_dir / _CATALOG_CHECK_STAMP).touch()
        self._catalog_checked_at = time.time()
        local_time = (self.metadata_dir / "scores.parquet").stat().st_mtime
        with start_action(action_type="prs_catalog:check_published_metadata") as action:
            try:
                published = published_cleaned_metadata_time()
            except Exception as exc:
                action.add_success_fields(outcome="check_failed", error=str(exc))
                return False
            if published is None or published <= local_time:
                action.add_success_fields(outcome="local_current", published=published, local=local_time)
                return False
            with TemporaryDirectory(dir=self.metadata_dir) as tmp:
                staging = Path(tmp)
                try:
                    pulled = pull_cleaned_parquets(staging)
                except Exception as exc:
                    action.add_success_fields(outcome="pull_failed", error=str(exc))
                    return False
                core = [staging / f for f in _CORE_CLEANED_FILES]
                if any(needs_pull(path) for path in core):
                    action.add_success_fields(outcome="pull_incomplete")
                    return False
                # All files read back: swap them in together, never a mix of versions.
                with self._cache_lock:
                    for path in pulled:
                        os.replace(path, self.metadata_dir / path.name)
            action.add_success_fields(outcome="pulled", published=published, local=local_time)
            return True

    def _try_pull_from_hf(self) -> bool:
        """Attempt to pull cleaned parquets from HuggingFace. Returns True on success."""
        try:
            pull_cleaned_parquets(self.metadata_dir)
            return self._has_cleaned_parquets()
        except Exception as exc:
            logger.debug("HF pull failed (will fall back to FTP): %s", exc)
            return False

    def _build_from_ftp(self) -> tuple[pl.LazyFrame, pl.LazyFrame, pl.LazyFrame, pl.LazyFrame]:
        """Download raw CSVs from EBI FTP, run cleanup pipeline, and persist cleaned parquets."""
        raw_dir = self.raw_metadata_dir

        scores_df = download_metadata_sheet("scores", raw_dir / "scores.parquet")
        perf_df = download_metadata_sheet("performance_metrics", raw_dir / "performance_metrics.parquet")
        eval_df = download_metadata_sheet("evaluation_sample_sets", raw_dir / "evaluation_sample_sets.parquet")
        pub_df = download_metadata_sheet("publications", raw_dir / "publications.parquet")
        dev_df = download_metadata_sheet(
            "score_development_samples", raw_dir / "score_development_samples.parquet"
        )

        scores_lf = clean_scores(scores_df)
        perf_lf = clean_performance_metrics(perf_df, eval_df)
        best_perf_lf = best_performance_per_score(perf_lf)
        pub_lf = clean_publications(pub_df)
        dev_lf = clean_score_development_samples(dev_df)

        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_parquet(scores_lf.collect(), self.metadata_dir / "scores.parquet")
        _atomic_write_parquet(perf_lf.collect(), self.metadata_dir / "performance.parquet")
        _atomic_write_parquet(best_perf_lf.collect(), self.metadata_dir / "best_performance.parquet")
        _atomic_write_parquet(pub_lf.collect(), self.metadata_dir / "publications.parquet")
        _atomic_write_parquet(dev_lf.collect(), self.metadata_dir / DEV_ANCESTRY_FILE)

        self._dev_ancestry_lf = dev_lf
        return scores_lf, perf_lf, best_perf_lf, pub_lf

    def _publication_schema_is_valid(self, lf: pl.LazyFrame) -> bool:
        """Return whether a publications LazyFrame supports PGP ID lookups."""
        columns = set(lf.collect_schema().names())
        return _PUBLICATIONS_REQUIRED_COLUMNS <= columns

    def _rebuild_publications(self) -> pl.LazyFrame | None:
        """Rebuild cleaned publications metadata from the raw cache or FTP."""
        raw_path = self.raw_metadata_dir / "publications.parquet"
        try:
            raw_df = download_metadata_sheet("publications", raw_path)
            pub_lf = clean_publications(raw_df)
            if not self._publication_schema_is_valid(pub_lf):
                logger.warning("Cleaned publications metadata lacks required columns")
                return None
            self.metadata_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_parquet(pub_lf.collect(), self.metadata_dir / "publications.parquet")
            return pub_lf
        except Exception as exc:
            logger.warning("Unable to rebuild publications metadata: %s", exc)
            return None

    def _dev_ancestry_schema_is_valid(self, lf: pl.LazyFrame) -> bool:
        """Return whether a development-ancestry LazyFrame supports the F19/F21 surface."""
        columns = set(lf.collect_schema().names())
        return _DEV_ANCESTRY_REQUIRED_COLUMNS <= columns

    def _rebuild_dev_ancestry(self) -> pl.LazyFrame | None:
        """Rebuild cleaned development-ancestry metadata from the raw cache or FTP."""
        raw_path = self.raw_metadata_dir / "score_development_samples.parquet"
        try:
            raw_df = download_metadata_sheet("score_development_samples", raw_path)
            dev_lf = clean_score_development_samples(raw_df)
            if not self._dev_ancestry_schema_is_valid(dev_lf):
                logger.warning("Cleaned development-ancestry metadata lacks required columns")
                return None
            self.metadata_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_parquet(dev_lf.collect(), self.metadata_dir / DEV_ANCESTRY_FILE)
            return dev_lf
        except Exception as exc:
            logger.warning("Unable to rebuild development-ancestry metadata: %s", exc)
            return None

    def _load_dev_ancestry_from_cache(self) -> pl.LazyFrame | None:
        """Load optional cleaned development-ancestry metadata, rebuilding stale caches.

        Older caches predate this sheet, so a missing or schema-incompatible file
        is rebuilt from the raw FTP sheet (cheap, ~12K rows) rather than failing.
        """
        dev_path = self.metadata_dir / DEV_ANCESTRY_FILE
        if not dev_path.exists():
            return self._rebuild_dev_ancestry()
        dev_lf = pl.scan_parquet(dev_path)
        if self._dev_ancestry_schema_is_valid(dev_lf):
            return dev_lf
        logger.info("Rebuilding stale development-ancestry metadata at %s", dev_path)
        return self._rebuild_dev_ancestry()

    def _load_quality_from_cache(self) -> pl.LazyFrame | None:
        """Load optional quality scores parquet (synced from HF)."""
        qpath = self.metadata_dir / "pgs_quality_scores.parquet"
        if not qpath.exists():
            return None
        return pl.scan_parquet(qpath)

    def _load_chip_coverage(self) -> pl.LazyFrame | None:
        """Load consumer-chip coverage, pivoted to one row per PGS ID.

        Looks for ``percentiles/chip_coverage.parquet`` locally; on a miss, pulls
        it once from the prs-percentiles HF dataset. The long (pgs_id, chip) table
        is pivoted to wide per-chip columns ``{chip}_array_ready`` (bool) and
        ``{chip}_coverage`` (float) so it can be joined onto scores by pgs_id.
        Returns None when no coverage data is available (e.g. offline first run).
        """
        cov_path = self._cache_dir / "percentiles" / "chip_coverage.parquet"
        if needs_pull(cov_path):
            try:
                pull_chip_coverage(self._cache_dir / "percentiles")
            except Exception as exc:
                logger.debug("Chip coverage HF pull failed: %s", exc)
        if not cov_path.exists():
            return None
        try:
            long = pl.read_parquet(cov_path)
        except (pl.exceptions.ComputeError, OSError) as exc:
            logger.warning("Corrupt chip_coverage.parquet (%s); deleting.", exc)
            cov_path.unlink(missing_ok=True)
            return None
        if long.height == 0:
            return None
        wide = long.pivot(
            on="chip",
            index="pgs_id",
            values=["array_ready", "coverage_ratio"],
        )
        # polars names pivoted columns like ``array_ready_gsa_v3`` /
        # ``coverage_ratio_gsa_v3``; rename to ``{chip}_array_ready`` / ``{chip}_coverage``.
        chips = long["chip"].unique().to_list()
        rename_map: dict[str, str] = {}
        for chip in chips:
            for src, dst in (
                (f"array_ready_{chip}", f"{chip}_array_ready"),
                (f"coverage_ratio_{chip}", f"{chip}_coverage"),
            ):
                if src in wide.columns:
                    rename_map[src] = dst
        wide = wide.rename(rename_map)
        return wide.lazy()

    @property
    def curation_dir(self) -> Path:
        """Where the curation tables are read: ``PRS_CURATION_DIR`` or ``<cache>/metadata/curation``."""
        override = os.environ.get(CURATION_DIR_ENV, "").strip()
        return Path(override).expanduser() if override else self.metadata_dir / "curation"

    def _curation_pull_due(self, directory: Path) -> bool:
        """Whether the HF copy must be (re-)pulled: unreadable/missing, or older than the max age."""
        if needs_pull(directory / "score_annotations.parquet"):
            return True
        stamp = directory / _CURATION_PULL_STAMP
        if not stamp.exists():
            return True
        age_hours = (time.time() - stamp.stat().st_mtime) / 3600.0
        return age_hours >= _curation_max_age_hours()

    def _check_curation_age(self) -> None:
        """Check even on projection hits. Only a cold, synchronous caller may wait."""
        if os.environ.get(CURATION_DIR_ENV, "").strip() or self._curation_refreshing:
            return
        last = self._curation_checked_at
        age = _curation_max_age_hours()
        if last is not None and (age == 0 or time.time() - last < age * 3600):
            return
        if last is None:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                self.refresh_curation()
                return
        self._start_curation_refresh(force=False, background=True)

    def refresh_curation(self, force: bool = False) -> Path | None:
        """Refresh on demand. Concurrent readers keep the last published copy."""
        if force:
            self._check_replaced_files()
        self._start_curation_refresh(force=force, background=False)
        directory = self.curation_dir
        return directory if (directory / "score_annotations.parquet").exists() else None

    def _start_curation_refresh(self, *, force: bool, background: bool) -> None:
        if os.environ.get(CURATION_DIR_ENV, "").strip():
            if force:
                self._invalidate_derived(_SELECTORS | {"directions"})
            return
        now = time.time()
        age = _curation_max_age_hours()
        with self._cache_lock:
            last = self._curation_checked_at
            if self._curation_refreshing or (
                not force and last is not None and (age == 0 or now - last < age * 3600)
            ):
                return
            self._curation_refreshing = True
            self._curation_checked_at = now
        if background:
            Thread(target=self._pull_curation, args=(force,), name="prs-curation", daemon=True).start()
        else:
            self._pull_curation(force)

    def _pull_curation(self, force: bool) -> None:
        directory = self.curation_dir
        try:
            if not force and not self._curation_pull_due(directory):
                # A process may start near the end of a cached copy's lifetime.
                self._curation_checked_at = (directory / _CURATION_PULL_STAMP).stat().st_mtime
                return
            directory.mkdir(parents=True, exist_ok=True)
            with start_action(action_type="prs_catalog:refresh_curation", directory=str(directory), force=force):
                with TemporaryDirectory(dir=directory) as tmp:
                    staging = Path(tmp)
                    # Missing optional files keep their last published versions.
                    for name in CURATION_FILES:
                        if (directory / name).is_file():
                            shutil.copy2(directory / name, staging / name)
                    pull_curation_tables(staging)
                    changes = _changed_files(staging, directory)
                    for path in changes:
                        if path.suffix == ".parquet":
                            pl.read_parquet(path)
                    with self._cache_lock:
                        for path in changes:
                            path.replace(directory / path.name)
                        if changes:
                            self._invalidate_derived(_SELECTORS | {"directions"})
                (directory / _CURATION_PULL_STAMP).touch()
        except Exception as exc:
            log_message(message_type="prs_catalog:curation_pull_failed", error=str(exc))
            logger.debug("Curation HF pull failed: %s", exc)
        finally:
            with self._cache_lock:
                self._curation_refreshing = False

    def _read_curation_table(self, name: str) -> pl.DataFrame | None:
        self._check_curation_age()
        path = self.curation_dir / name
        if not path.exists():
            return None
        try:
            return pl.read_parquet(path)
        except (pl.exceptions.ComputeError, OSError) as exc:
            logger.warning("Unreadable curation table %s (%s); ignoring it.", path, exc)
            return None

    def score_directions(self) -> pl.DataFrame:
        """Curated direction per PGS ID (``score_direction.SCORE_DIRECTION_COLUMNS`` + ``pgs_id``).

        Resolved rows come from ``score_annotations.parquet``, ``in_review`` /
        ``no_direction`` rows from ``curation_review.parquet``. Empty when no curation
        is available, so every consumer degrades to "not curated".
        """
        self._check_curation_age()
        return self._cached(("directions",), lambda: score_direction_table(
            self._read_curation_table("score_annotations.parquet"),
            self._read_curation_table("curation_review.parquet"),
        )).clone()

    def score_direction(self, pgs_id: str) -> dict[str, object] | None:
        """Curated direction of one score, or None when it is not curated."""
        rows = self.score_directions().filter(pl.col("pgs_id") == pgs_id.upper())
        return rows.row(0, named=True) if rows.height else None

    def curation_tables(self) -> dict[str, pl.DataFrame]:
        """Published curation tables keyed by short name: ``annotations``, ``review``, ``clusters``, ``search_terms``.

        Missing tables are absent from the dict (e.g. offline before the first pull).
        """
        names = {
            "annotations": "score_annotations.parquet",
            "review": "curation_review.parquet",
            "clusters": "trait_clusters.parquet",
            "search_terms": "concept_search_terms.parquet",
        }
        tables: dict[str, pl.DataFrame] = {}
        for key, filename in names.items():
            frame = self._read_curation_table(filename)
            if frame is not None:
                tables[key] = frame
        return tables

    def curation_manifest(self) -> dict[str, object]:
        """``curation_manifest.json`` of the tables in use (empty when unavailable)."""
        import json

        self._check_curation_age()
        path = self.curation_dir / "curation_manifest.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except (ValueError, OSError):
            return {}

    def _load_catalog_flags(self, *, allow_network: bool = True) -> pl.LazyFrame | None:
        """Load catalog scoring flags (canary-collapse exclusions), pulling from HF on miss."""
        from just_prs.canary_audit import catalog_flags_path

        flags_path = catalog_flags_path(self._cache_dir)
        if allow_network and needs_pull(flags_path):
            try:
                pull_catalog_scoring_flags(self.metadata_dir)
            except Exception as exc:
                logger.debug("Catalog scoring flags HF pull failed: %s", exc)
        if not flags_path.exists():
            return None
        try:
            df = pl.read_parquet(flags_path)
        except (pl.exceptions.ComputeError, OSError) as exc:
            logger.warning("Corrupt catalog_scoring_flags.parquet (%s); deleting.", exc)
            flags_path.unlink(missing_ok=True)
            return None
        if df.height == 0:
            return None
        return df.lazy()

    def excluded_catalog_pgs_ids(self) -> list[str]:
        """PGS IDs flagged ``exclude_from_catalog`` (canary collapse, etc.)."""
        if not self._catalog_flags_loaded:
            self._catalog_flags_lf = self._cached(("flags",), self._load_catalog_flags)
            self._catalog_flags_loaded = True
        if self._catalog_flags_lf is None:
            return []
        from just_prs.canary_audit import excluded_pgs_ids
        return excluded_pgs_ids(self._catalog_flags_lf.collect())

    def _load_publications_from_cache(self) -> pl.LazyFrame | None:
        """Load optional cleaned publications metadata, rebuilding stale caches."""
        pub_path = self.metadata_dir / "publications.parquet"
        if not pub_path.exists():
            return self._rebuild_publications()

        pub_lf = pl.scan_parquet(pub_path)
        if self._publication_schema_is_valid(pub_lf):
            return pub_lf

        logger.info("Rebuilding stale publications metadata at %s", pub_path)
        return self._rebuild_publications()

    def _load_all(self) -> None:
        self._cached(("metadata",), self._load_metadata)
        if self._loaded_scores_version is None and self._scores_lf is not None:
            self._loaded_scores_version = _file_version(self.metadata_dir / "scores.parquet")
        self._check_catalog_age()

    def _check_catalog_age(self) -> None:
        """A long-running catalog asks HF again once per ``PRS_CATALOG_MAX_AGE_HOURS``.

        The check runs in a background thread; readers keep the current snapshot
        until a newer published list has been swapped in, then the cleaned
        projections are rebuilt on their next read. Age ``0`` means at load only.
        """
        age = _catalog_max_age_hours()
        last = self._catalog_checked_at
        if age == 0 or self._catalog_refreshing or (last is not None and time.time() - last < age * 3600):
            return
        with self._cache_lock:
            if self._catalog_refreshing or self._scores_lf is None or not self._has_cleaned_parquets():
                return
            self._catalog_refreshing = True
            self._catalog_checked_at = time.time()
            thread = Thread(target=self._refresh_loaded_catalog, name="prs-catalog-refresh", daemon=True)
            self._catalog_refresh_thread = thread
        thread.start()

    def _refresh_loaded_catalog(self) -> None:
        try:
            replaced = self._refresh_cleaned_parquets_if_newer()
            # Processes sharing the cache share the stamp: another one may have
            # swapped in the newer list while this one's check was not due.
            current = _file_version(self.metadata_dir / "scores.parquet")
            if not replaced and current == self._loaded_scores_version:
                return
            with self._cache_lock:
                self._loaded_scores_version = current
                self._scores_lf = pl.scan_parquet(self.metadata_dir / "scores.parquet")
                self._perf_lf = pl.scan_parquet(self.metadata_dir / "performance.parquet")
                self._best_perf_lf = pl.scan_parquet(self.metadata_dir / "best_performance.parquet")
                self._publications_lf = self._load_publications_from_cache()
                self._dev_ancestry_lf = self._load_dev_ancestry_from_cache()
                self._quality_lf = self._load_quality_from_cache()
                self._invalidate_derived(_CLEANED)
        except Exception as exc:
            log_message(message_type="prs_catalog:catalog_refresh_failed", error=str(exc))
        finally:
            with self._cache_lock:
                self._catalog_refreshing = False

    def _load_metadata(self) -> None:
        """Load cleaned LazyFrames, using the fallback chain:
        local cleaned parquet -> HF pull -> raw FTP + cleanup.
        """
        if self._scores_lf is not None:
            return

        with start_action(action_type="prs_catalog:load_all"):
            if self._has_cleaned_parquets():
                self._refresh_cleaned_parquets_if_newer()
                self._scores_lf = pl.scan_parquet(self.metadata_dir / "scores.parquet")
                self._perf_lf = pl.scan_parquet(self.metadata_dir / "performance.parquet")
                self._best_perf_lf = pl.scan_parquet(self.metadata_dir / "best_performance.parquet")
                self._publications_lf = self._load_publications_from_cache()
                self._dev_ancestry_lf = self._load_dev_ancestry_from_cache()
                self._quality_lf = self._load_quality_from_cache()
                return

            if self._try_pull_from_hf():
                self._scores_lf = pl.scan_parquet(self.metadata_dir / "scores.parquet")
                self._perf_lf = pl.scan_parquet(self.metadata_dir / "performance.parquet")
                self._best_perf_lf = pl.scan_parquet(self.metadata_dir / "best_performance.parquet")
                self._publications_lf = self._load_publications_from_cache()
                self._dev_ancestry_lf = self._load_dev_ancestry_from_cache()
                self._quality_lf = self._load_quality_from_cache()
                return

            scores_lf, perf_lf, best_perf_lf, pub_lf = self._build_from_ftp()
            self._scores_lf = scores_lf
            self._perf_lf = perf_lf
            self._best_perf_lf = best_perf_lf
            self._publications_lf = pub_lf
            self._quality_lf = self._load_quality_from_cache()

    def _ensure_scores(self) -> pl.LazyFrame:
        self._load_all()
        assert self._scores_lf is not None
        return self._scores_lf

    def _ensure_performance(self) -> pl.LazyFrame:
        self._load_all()
        assert self._perf_lf is not None
        return self._perf_lf

    def _ensure_best_performance(self) -> pl.LazyFrame:
        self._load_all()
        assert self._best_perf_lf is not None
        return self._best_perf_lf

    def build_cleaned_parquets(self, output_dir: Path | None = None) -> dict[str, Path]:
        """Run the full cleanup pipeline and persist 3 cleaned parquet files.

        Downloads raw CSVs from EBI FTP (caching in raw/ subdir), applies the
        cleanup pipeline, and writes scores.parquet, performance.parquet, and
        best_performance.parquet to output_dir.

        Args:
            output_dir: Where to write the cleaned parquets. Defaults to self.metadata_dir.

        Returns:
            Dict mapping table name to its output path.
        """
        dest = output_dir or self.metadata_dir
        return self._cached(("rebuild", dest), lambda: self._rebuild_metadata(dest), retain=False)

    def _rebuild_metadata(self, dest: Path) -> dict[str, Path]:
        dest.mkdir(parents=True, exist_ok=True)
        raw_dir = self.raw_metadata_dir

        with start_action(action_type="prs_catalog:build_cleaned_parquets", output_dir=str(dest)):
            scores_df = download_metadata_sheet("scores", raw_dir / "scores.parquet", overwrite=True)
            perf_df = download_metadata_sheet("performance_metrics", raw_dir / "performance_metrics.parquet", overwrite=True)
            eval_df = download_metadata_sheet("evaluation_sample_sets", raw_dir / "evaluation_sample_sets.parquet", overwrite=True)
            pub_df = download_metadata_sheet("publications", raw_dir / "publications.parquet", overwrite=True)
            dev_df = download_metadata_sheet(
                "score_development_samples", raw_dir / "score_development_samples.parquet", overwrite=True
            )

            scores_lf = clean_scores(scores_df)
            perf_lf = clean_performance_metrics(perf_df, eval_df)
            best_perf_lf = best_performance_per_score(perf_lf)
            pub_lf = clean_publications(pub_df)
            dev_lf = clean_score_development_samples(dev_df)

            paths: dict[str, Path] = {}
            with TemporaryDirectory(dir=dest) as tmp:
                for name, lf in [
                    ("scores", scores_lf), ("performance", perf_lf), ("best_performance", best_perf_lf),
                    ("publications", pub_lf), (DEV_ANCESTRY_FILE.removesuffix(".parquet"), dev_lf),
                ]:
                    paths[name] = dest / f"{name}.parquet"
                    lf.collect().write_parquet(Path(tmp) / paths[name].name)
                with self._cache_lock:
                    for path in paths.values():
                        (Path(tmp) / path.name).replace(path)
                    self._scores_lf = scores_lf
                    self._loaded_scores_version = _file_version(self.metadata_dir / "scores.parquet")
                    self._perf_lf = perf_lf
                    self._best_perf_lf = best_perf_lf
                    self._publications_lf = pub_lf
                    self._dev_ancestry_lf = dev_lf
                    self._quality_lf = self._load_quality_from_cache()
                    self._invalidate_derived(_CLEANED)

        return paths

    def push_to_hf(self, token: str | None = None, repo_id: str | None = None) -> None:
        """Push cleaned metadata and scoring parquets to the combined HF dataset.

        Always rebuilds the cleaned metadata from EBI's current sheets first: a
        local copy may be the one this catalog pulled from Hugging Face, and
        pushing it back would republish the old list. Scoring parquets must
        already exist in ``<cache_dir>/scores/``.

        Args:
            token: HF API token. If None, loaded from .env / HF_TOKEN env var.
            repo_id: HF dataset repo ID. Defaults to just-dna-seq/pgs-catalog.
        """
        from just_prs.hf import push_pgs_catalog, DEFAULT_HF_CATALOG_REPO

        self.build_cleaned_parquets()

        scores_dir = self._cache_dir / "scores"
        if not scores_dir.exists() or not any(scores_dir.glob("*_hmPOS_*.parquet")):
            raise FileNotFoundError(
                f"No scoring parquets found in {scores_dir}. "
                "Download scoring files first via 'prs catalog bulk download-scores' "
                "or the pipeline."
            )

        push_pgs_catalog(
            metadata_dir=self.metadata_dir,
            scores_dir=scores_dir,
            repo_id=repo_id or DEFAULT_HF_CATALOG_REPO,
            token=token,
        )

    @property
    def percentiles_dir(self) -> Path:
        """Directory for reference distribution parquets."""
        return self._cache_dir / "percentiles"

    def reference_distributions(self, panel: str = "1000g", *, allow_network: bool = True) -> pl.LazyFrame:
        """Return a reference distribution LazyFrame for the given panel.

        Columns: pgs_id, superpopulation, mean, std, n, median, p5, p25, p75, p95.
        Auto-pulls from HuggingFace (just-dna-seq/prs-percentiles) if not cached locally.

        Falls back to the legacy ``reference_distributions.parquet`` filename for
        backward compatibility when the panel-aware file is not found locally.

        Args:
            panel: Reference panel identifier (e.g. ``1000g``, ``hgdp_1kg``).
        """
        if panel in self._ref_dist_cache:
            return self._ref_dist_cache[panel]

        panel_file = distributions_filename(panel)
        local = self.percentiles_dir / panel_file
        legacy = self.percentiles_dir / "reference_distributions.parquet"

        if needs_pull(local):
            if panel == "1000g" and not needs_pull(legacy):
                local = legacy
                self._ref_dist_source[panel] = "local_legacy_cache"
            else:
                with start_action(action_type="prs_catalog:pull_reference_distributions", panel=panel):
                    if not allow_network:
                        raise FileNotFoundError(local)
                    pulled = self._cached(
                        ("pull_reference", panel), lambda: self._pull_reference(panel), retain=False,
                    )
                    if pulled is None or not local.exists():
                        empty = pl.LazyFrame(
                            schema={
                                "pgs_id": pl.Utf8,
                                "superpopulation": pl.Utf8,
                                "mean": pl.Float64,
                                "std": pl.Float64,
                                "n": pl.Int64,
                                "median": pl.Float64,
                                "p5": pl.Float64,
                                "p25": pl.Float64,
                                "p75": pl.Float64,
                                "p95": pl.Float64,
                            }
                        )
                        self._ref_dist_cache[panel] = empty
                        self._ref_dist_source[panel] = "unavailable"
                        return empty
                    self._ref_dist_source[panel] = "hf_sync"
        else:
            self._ref_dist_source[panel] = "local_cache"

        df = pl.read_parquet(local)
        bad_ids = self._reference_error_ids(panel, df)
        if bad_ids:
            df = df.filter(~pl.col("pgs_id").is_in(bad_ids))
            logger.warning(
                "Filtered %s untrustworthy reference PGS IDs from %s.",
                len(bad_ids),
                local,
            )
        if not allow_network and not self._catalog_flags_loaded:
            from just_prs.canary_audit import excluded_pgs_ids

            flags = self._load_catalog_flags(allow_network=False)
            excluded = excluded_pgs_ids(flags.collect()) if flags is not None else []
        else:
            excluded = self.excluded_catalog_pgs_ids()
        if excluded:
            before = df["pgs_id"].n_unique()
            df = df.filter(~pl.col("pgs_id").is_in(excluded))
            dropped = before - df["pgs_id"].n_unique()
            if dropped:
                logger.warning(
                    "Filtered %s canary-excluded reference PGS IDs from %s.",
                    dropped,
                    local,
                )
        lf = df.lazy()
        if allow_network:
            self._ref_dist_cache[panel] = lf
        return lf

    def _reference_error_ids(self, panel: str, legacy_df: pl.DataFrame) -> set[str]:
        """PGS IDs with an ERROR-severity reference audit issue (the audit sidecar, else recomputed)."""
        issue_path = self.percentiles_dir / f"{panel}_distribution_quality_issues.parquet"
        quality_path = self.percentiles_dir / f"{panel}_quality.parquet"
        if issue_path.exists():
            issue_df = pl.read_parquet(issue_path)
        else:
            quality_df = pl.read_parquet(quality_path) if quality_path.exists() else None
            issue_df = reference_distribution_audit_issues(legacy_df, quality_df)
        return set(issue_df.filter(pl.col("severity") == "ERROR")["pgs_id"].unique().to_list())

    def reference_distributions_by_sex(self, panel: str = "1000g") -> pl.LazyFrame | None:
        """Per-sex, per-X-coding reference curves, or None when none are published.

        Columns: pgs_id, superpopulation, sex (``all``/``male``/``female``), x_coding
        (``copies``/``dosage_compensation``), mean, std, n, median, p5, p25, p75, p95.
        Pulled from HuggingFace on a local miss. The same PGS IDs are dropped as from
        :meth:`reference_distributions` (ERROR audit issues and canary exclusions), so
        a score quarantined there never gets a percentile from here either.
        """
        if panel in self._ref_dist_by_sex_cache:
            return self._ref_dist_by_sex_cache[panel]
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

        local = self.percentiles_dir / distributions_by_sex_filename(panel)
        if needs_pull(local):
            try:
                pulled = self._cached(
                    ("pull_by_sex", panel),
                    # Checked again: another reader's pull may have ended since.
                    lambda: pull_reference_distributions_by_sex(self.percentiles_dir, panel=panel) if needs_pull(local) else local,
                    retain=False,
                )
            except (HfHubHTTPError, LocalEntryNotFoundError, OSError) as exc:
                # The legacy curves still answer; the caller falls back to them.
                log_message(message_type="prs_catalog:by_sex_pull_failed", panel=panel, error=str(exc))
                pulled = None
            if pulled is None or not local.exists():
                self._ref_dist_by_sex_cache[panel] = None
                return None

        self.reference_distributions(panel=panel)  # pulls the audit sidecars when missing
        legacy = self.percentiles_dir / distributions_filename(panel)
        legacy_df = pl.read_parquet(legacy) if legacy.exists() else pl.read_parquet(local).head(0)
        excluded = self._reference_error_ids(panel, legacy_df) | set(self.excluded_catalog_pgs_ids())
        lf = pl.read_parquet(local).filter(~pl.col("pgs_id").is_in(excluded)).lazy()
        self._ref_dist_by_sex_cache[panel] = lf
        return lf

    def _refresh_reference_distributions(self, panel: str = "1000g", *, force: bool = False) -> None:
        """Coalesce overlapping pulls and only retry a percentile miss once per panel."""
        with self._cache_lock:
            if panel in self._ref_dist_refresh_attempted and not force:
                return
            self._ref_dist_refresh_attempted.add(panel)
        self._cached(("pull_reference", panel), lambda: self._pull_reference(panel), retain=False)

    def _pull_reference(self, panel: str) -> Path | None:
        directory = self.percentiles_dir
        directory.mkdir(parents=True, exist_ok=True)
        with start_action(action_type="prs_catalog:refresh_reference_distributions", panel=panel):
            with TemporaryDirectory(dir=directory) as tmp:
                staging = Path(tmp)
                try:
                    pulled = pull_reference_distributions(staging, panel=panel)
                except Exception as exc:
                    log_message(message_type="prs_catalog:reference_pull_failed", panel=panel, error=str(exc))
                    return None
                if pulled is None:
                    return None
                changes = _changed_files(staging, directory)
                affected = set()
                if panel == "1000g":
                    affected.add("ui_distributions")
                    if any(path.name == "1000g_distribution_quality_issues.parquet" for path in changes):
                        affected.update(_UI_GRIDS | {"ui_audit"})
                with self._cache_lock:
                    for path in changes:
                        path.replace(directory / path.name)
                    self._ref_dist_cache.pop(panel, None)
                    self._ref_dist_by_sex_cache.pop(panel, None)
                    self._ref_dist_source[panel] = "hf_sync"
                    if affected:
                        self._invalidate_derived(affected)
                return directory / distributions_filename(panel)

    def refresh_reference_cache(self, panel: str = "1000g") -> None:
        """Force-pull this panel's distributions and audit sidecars."""
        self._check_replaced_files()
        self._refresh_reference_distributions(panel, force=True)

    def reload(self) -> None:
        """Force re-download of all metadata on next access."""
        with self._cache_lock:
            self._reset_metadata()

    def _reset_metadata(self) -> None:
        self._scores_lf = None
        self._loaded_scores_version = None
        self._perf_lf = None
        self._best_perf_lf = None
        self._publications_lf = None
        self._ref_dist_cache.clear()
        self._ref_dist_by_sex_cache.clear()
        self._ref_dist_refresh_attempted.clear()
        self._ref_dist_source.clear()
        self._catalog_flags_lf = None
        self._catalog_flags_loaded = False
        self._chip_coverage_lf = None
        self._chip_coverage_loaded = False
        self._curation_checked_at = None
        self._quality_lf = None
        self._dev_ancestry_lf = None
        self._invalidate_derived()
        for p in self.metadata_dir.glob("*.parquet"):
            p.unlink()
        raw_dir = self.raw_metadata_dir
        if raw_dir.exists():
            for p in raw_dir.glob("*.parquet"):
                p.unlink()

    def scores(
        self,
        genome_build: str | None = None,
        include_harmonized: bool = True,
        include_excluded: bool = False,
    ) -> pl.LazyFrame:
        """Return cleaned scores LazyFrame, optionally filtered by genome build.

        When ``pgs_quality_scores.parquet`` is available (synced from HF),
        ``synthetic_quality_score`` and ``quality_label`` are joined in.

        Args:
            genome_build: If provided, filter to scores matching this canonical build
                          (GRCh37, GRCh38, GRCh36). Scores with build=NR are excluded
                          unless ``include_harmonized`` is True.
            include_harmonized: When True (default), also include scores whose original
                          build differs from ``genome_build`` but for which harmonized
                          scoring files exist. An ``is_harmonized`` boolean column is
                          added: True for scores whose original build != requested build.
            include_excluded: When False (default), drop PGS IDs flagged
                          ``exclude_from_catalog`` (canary-collapse quarantine).
        """
        self._check_curation_age()
        key = ("scores", genome_build, include_harmonized, include_excluded)
        return self._cached(key, lambda: self._build_scores_frame(
            genome_build, include_harmonized, include_excluded,
        )).lazy()

    def _build_scores_frame(
        self, genome_build: str | None, include_harmonized: bool, include_excluded: bool,
    ) -> pl.DataFrame:
        lf = self._ensure_scores()
        if genome_build is not None:
            native_filter = pl.col("genome_build").eq(genome_build)
            if include_harmonized:
                harmonizable = _HARMONIZABLE_BUILDS.get(genome_build, set())
                if harmonizable:
                    lf = lf.filter(native_filter | pl.col("genome_build").is_in(list(harmonizable)))
                else:
                    lf = lf.filter(native_filter)
            else:
                lf = lf.filter(native_filter)
            lf = lf.with_columns(
                (~pl.col("genome_build").eq(genome_build)).alias("is_harmonized"),
            )
        else:
            lf = lf.with_columns(pl.lit(False).alias("is_harmonized"))
        if self._quality_lf is not None:
            quality_cols = self._quality_lf.select(
                "pgs_id", "synthetic_score", "combined_quality_score", "quality_label",
            )
            lf = lf.join(quality_cols, on="pgs_id", how="left")
        if not self._chip_coverage_loaded:
            self._chip_coverage_lf = self._cached(("chip",), self._load_chip_coverage)
            self._chip_coverage_loaded = True
        if self._chip_coverage_lf is not None:
            lf = lf.join(self._chip_coverage_lf, on="pgs_id", how="left")
        if self._dev_ancestry_lf is not None:
            dev_cols = self._dev_ancestry_lf.select(
                [c for c in _DEV_ANCESTRY_SCORES_COLS if c in self._dev_ancestry_lf.collect_schema().names()]
            )
            lf = lf.join(dev_cols, on="pgs_id", how="left")
        # Curated direction columns are always present (null = not curated) so consumers never branch on schema.
        lf = lf.join(self.score_directions().lazy(), on="pgs_id", how="left")
        if not include_excluded:
            excluded = self.excluded_catalog_pgs_ids()
            if excluded:
                lf = lf.filter(~pl.col("pgs_id").is_in(excluded))
        return lf.collect()

    def performance(self, pgs_id: str | None = None) -> pl.LazyFrame:
        """Return cleaned performance metrics LazyFrame.

        Args:
            pgs_id: If provided, filter to metrics for this specific PGS ID.

        Returns:
            Cleaned LazyFrame with parsed numeric metric columns (or_estimate,
            auroc_estimate, etc.) and evaluation context (n_individuals, ancestry_broad).
        """
        lf = self._ensure_performance()
        if pgs_id is not None:
            lf = lf.filter(pl.col("pgs_id").eq(pgs_id))
        return lf

    def _best_performance_frame(self) -> pl.DataFrame:
        return self._cached(("best_performance",), lambda: self._ensure_best_performance().collect())

    def _publications_frame(self) -> pl.DataFrame | None:
        def load() -> pl.DataFrame | None:
            self._load_all()
            return None if self._publications_lf is None else self._publications_lf.collect()

        return self._cached(("publications",), load)

    def best_performance(self, pgs_id: str | None = None) -> pl.LazyFrame:
        """Return best performance metric per PGS ID (largest sample, European-preferred).

        Args:
            pgs_id: If provided, filter to the best metric for this specific PGS ID.
        """
        lf = self._best_performance_frame().lazy()
        if pgs_id is not None:
            lf = lf.filter(pl.col("pgs_id").eq(pgs_id))
        return lf

    def publications(self, pgp_id: str | None = None) -> pl.LazyFrame | None:
        """Return cleaned publications LazyFrame, optionally filtered by PGP ID.

        Returns None when the publications parquet is unavailable (older cache
        that predates publications support).

        Args:
            pgp_id: If provided, filter to this specific PGP ID.

        Returns:
            Cleaned LazyFrame with columns: pgp_id, pmid, doi, title, authors,
            journal, date_publication. None if publications data unavailable.
        """
        frame = self._publications_frame()
        if frame is None:
            return None
        lf = frame.lazy()
        if pgp_id is not None:
            lf = lf.filter(pl.col("pgp_id").eq(pgp_id))
        return lf

    def development_ancestry(self, pgs_id: str | None = None) -> pl.LazyFrame | None:
        """Return per-score development-ancestry metadata (F19/F21), one row per PGS ID.

        Surfaces the *development* (training/discovery) ancestry — distinct from
        the *evaluation* ancestry exposed via :meth:`best_performance` — derived
        from the PGS Catalog ``score_development_samples`` sheet. Columns include
        ``dev_ancestry_broad`` (dominant, sample-weighted), ``dev_ancestries``
        (distinct categories), ``dev_ancestry_distribution`` (JSON
        ``{ancestry: fraction}``), ``dev_is_multi_ancestry``, ``dev_sample_size``
        (larger of GWAS/training stage totals), and per-stage breakdowns. This is
        the structured input a score x sample x panel coherence check would read.

        Returns None when the development-ancestry parquet is unavailable (e.g. an
        offline first run that could neither pull from HF nor reach FTP).

        Args:
            pgs_id: If provided, filter to this specific PGS ID.
        """
        self._load_all()
        if self._dev_ancestry_lf is None:
            return None
        lf = self._dev_ancestry_lf
        if pgs_id is not None:
            lf = lf.filter(pl.col("pgs_id").eq(pgs_id.upper()))
        return lf

    def search(
        self,
        query: str,
        genome_build: str | None = None,
        include_harmonized: bool = True,
    ) -> pl.LazyFrame:
        """Search scores by text query across pgs_id, name, trait_reported, and trait_efo.

        Case-insensitive substring match, plus the synonym-aware match of
        :meth:`search_pgs_ids` (every word of the query among a score's names,
        including the labels and aliases of its curated concept), so "night owl"
        finds chronotype scores. Returns cleaned scores LazyFrame filtered to
        matching rows.

        Args:
            query: Search term (case-insensitive substring match)
            genome_build: Optional genome build filter (canonical form)
            include_harmonized: Include harmonized (cross-build) scores (default True)
        """
        lf = self.scores(genome_build=genome_build, include_harmonized=include_harmonized)
        term = query.strip().lower()
        if not term:
            return lf
        matched = (
            pl.col("pgs_id").str.to_lowercase().str.contains(term, literal=True)
            | pl.col("name").str.to_lowercase().str.contains(term, literal=True)
            | pl.col("trait_reported").str.to_lowercase().str.contains(term, literal=True)
            | pl.col("trait_efo").str.to_lowercase().str.contains(term, literal=True)
        )
        synonym_ids = self.search_pgs_ids(query)
        if synonym_ids:
            matched = matched | pl.col("pgs_id").is_in(sorted(synonym_ids))
        return lf.filter(matched)

    def search_terms(self) -> pl.DataFrame:
        """Every searchable name of every score (``trait_search.score_search_terms``), cached.

        Catalog names plus, for curated scores, all terms of their concept from
        ``concept_search_terms.parquet``.
        """
        self._check_curation_age()
        return self._cached(("search_terms",), self._build_search_terms).clone()

    def _build_search_terms(self) -> pl.DataFrame:
        from just_prs.trait_search import score_search_terms

        scores = self._ensure_scores().select(
            "pgs_id", "name", "trait_reported", "trait_efo", "trait_efo_id",
        ).collect()
        concept_terms = self._read_curation_table("concept_search_terms.parquet")
        score_concepts = self.score_directions().filter(pl.col("cluster").is_not_null()).select("pgs_id", "cluster")
        return score_search_terms(scores, concept_terms, score_concepts)

    def search_pgs_ids(self, query: str) -> set[str]:
        """PGS IDs whose names (catalog + curated concept terms) contain every word of ``query``."""
        from just_prs.trait_search import match_search_text

        return match_search_text(self._search_text(), query)

    def _search_text(self) -> pl.DataFrame:
        from just_prs.trait_search import score_search_text

        self._check_curation_age()
        return self._cached(("search_text",), lambda: score_search_text(self.search_terms()))

    def score_info_row(
        self, pgs_id: str, genome_build: str | None = None
    ) -> dict[str, object] | None:
        """Get cleaned score metadata for a single PGS ID as a dict.

        Returns None if the PGS ID is not found. When ``genome_build`` is given,
        an ``is_harmonized`` boolean is added — True when the score's original
        development build differs from ``genome_build`` (i.e. it is scored via a
        harmonized file rather than natively), mirroring :meth:`scores`.
        ``is_harmonized`` is inherently build-relative, so it is only populated
        when a target build is supplied (left absent otherwise rather than guessed).
        """
        rows = (
            self._ensure_scores()
            .filter(pl.col("pgs_id").eq(pgs_id.upper()))
            .collect()
        )
        if rows.height == 0:
            return None
        row = rows.row(0, named=True)
        if genome_build is not None:
            original = row.get("genome_build")
            row["is_harmonized"] = original is not None and original != genome_build
        if self._dev_ancestry_lf is not None:
            dev_rows = self._dev_ancestry_lf.filter(pl.col("pgs_id").eq(pgs_id.upper())).collect()
            if dev_rows.height:
                dev = dev_rows.row(0, named=True)
                row.update({k: v for k, v in dev.items() if k != "pgs_id"})
        direction = self.score_direction(pgs_id) or {}
        row.update({column: direction.get(column) for column in SCORE_DIRECTION_COLUMNS})
        return row

    @property
    def ancestry_dir(self) -> Path:
        """Directory for cached ancestry-PCA models (pulled from HF)."""
        return self._cache_dir / "ancestry"

    def _ensure_ancestry_model(self, panel: str, build: str) -> Path | None:
        """Return the local ancestry-model dir, pulling from HF on a miss.

        Mirrors the ``_load_chip_coverage`` lazy-pull pattern. Returns None when the
        model is unavailable (e.g. offline first run with nothing cached).
        """
        model_dir = self.ancestry_dir
        from just_prs import ancestry_adapter  # loads just-vcf: see just_prs.vcf

        paths = ancestry_adapter.panel_paths(model_dir, panel, build)
        if not any(needs_pull(path) for path in paths.values()):
            return model_dir
        try:
            pull_ancestry_model(model_dir, panel, build)
        except Exception as exc:  # noqa: BLE001 - lazy pull is best-effort
            logger.debug("Ancestry model HF pull failed: %s", exc)
        return model_dir if all(not needs_pull(path) for path in paths.values()) else None

    def infer_ancestry(
        self,
        genotypes_path: Path | str | None = None,
        *,
        genotypes_lf: pl.LazyFrame | None = None,
        panel: str = "1000g",
        sample_build: str | None = None,
        resolution: str = "superpop",
    ) -> AncestryInference:
        """Infer a sample's genetic ancestry (super-population) — see AncestryInference.

        ``resolution="population"`` classifies at the model's fine-population level (e.g.
        HGDP ``Russian``); the broad super-pop is kept in ``superpopulation`` and the fine
        call in ``fine_population``.

        Resolves the genome build implicitly to **GRCh38** when ``sample_build`` is not
        given and cannot be detected. If the resolved build differs from the model build,
        the genotypes are lifted via :mod:`just_prs.liftover`. The model is pulled from HF
        on a local-cache miss. Runtime is pure-Python (no plink2).

        Provide either ``genotypes_path`` (VCF/array/normalized parquet) or ``genotypes_lf``.
        """
        from just_prs import ancestry_adapter  # loads just-vcf: see just_prs.vcf

        frame, build = ancestry_adapter.ancestry_input(genotypes_path, genotypes_lf, sample_build)
        model_build = _ANCESTRY_PANEL_BUILD.get(panel, "GRCh38")
        model_dir = self._ensure_ancestry_model(panel, model_build)
        if model_dir is None:
            return AncestryInference(panel=panel, genome_build=model_build, superpopulation="UNKNOWN")
        return ancestry_adapter.infer_ancestry(
            model_dir, ancestry_adapter.frame_for_build(frame, build, model_build),
            panel=panel, build=model_build, resolution=resolution,
        )

    def infer_ancestry_consensus(
        self,
        genotypes_path: Path | str | None = None,
        *,
        genotypes_lf: pl.LazyFrame | None = None,
        panels: tuple[str, ...] = ("1000g", "hgdp_1kg"),
        sample_build: str | None = None,
        include_prive: bool = False,
        include_aadr: bool = False,
        resolution: str = "superpop",
    ) -> AncestryConsensus:
        """Pool panel readings with just-vcf, sharing one prepared facet per assembly."""
        from just_prs import ancestry_adapter  # loads just-vcf: see just_prs.vcf

        frame, build = ancestry_adapter.ancestry_input(genotypes_path, genotypes_lf, sample_build)
        requested = (*panels, "aadr_ho") if include_aadr else panels
        models = {}
        for panel in dict.fromkeys(requested):
            assembly = _ANCESTRY_PANEL_BUILD.get(panel, "GRCh38")
            if self._ensure_ancestry_model(panel, assembly) is not None:
                models[panel] = assembly
        return ancestry_adapter.infer_panels(
            frame, build, self.ancestry_dir, models, resolution, include_prive,
        )

    def infer_ancestry_prive(
        self,
        genotypes_path: Path | str | None = None,
        *,
        genotypes_lf: pl.LazyFrame | None = None,
        sample_build: str | None = None,
    ) -> dict[str, object] | None:
        """Return Privé group proportions and their continental rollup if installed."""
        directory = self.ancestry_dir / "prive"
        from just_prs import ancestry_adapter  # loads just-vcf: see just_prs.vcf

        if not ancestry_adapter.prive_available(directory):
            return None
        frame, build = ancestry_adapter.ancestry_input(genotypes_path, genotypes_lf, sample_build)
        return ancestry_adapter.infer_prive(frame, build, directory)

    def assess_ancestry_coherence(
        self,
        pgs_id: str,
        ancestry: "AncestryInference | str | None" = None,
        *,
        genome_build: str | None = None,
    ):
        """Score x sample x panel ancestry coherence verdict — see AncestryCoherence.

        ``ancestry`` may be a precomputed :class:`AncestryInference`, a bare
        super-population string, or None (verdict abstains on the sample leg). Compares
        against the score's development ancestry (``development_ancestry``) and the
        percentile reference-panel ancestry. Advisory only.
        """
        from just_prs.models import AncestryCoherence, AncestryInference

        sample_sp: str | None = None
        if isinstance(ancestry, AncestryInference):
            sample_sp = ancestry.superpopulation
        elif isinstance(ancestry, str):
            sample_sp = ancestry
        if sample_sp == "UNKNOWN":
            sample_sp = None

        # Score development ancestry (broad + distribution) from the cleaned sheet.
        dev_sp: str | None = None
        dev_frac: float | None = None
        dev_lf = self.development_ancestry(pgs_id)
        if dev_lf is not None:
            rows = dev_lf.collect()
            if rows.height:
                r = rows.row(0, named=True)
                dev_sp = _broad_to_superpop(r.get("dev_ancestry_broad"))
                dist_json = r.get("dev_ancestry_distribution")
                if dist_json and sample_sp:
                    import json as _json

                    dist = _json.loads(dist_json)
                    # Sum fractions of broad labels that map to the sample's super-pop.
                    dev_frac = sum(
                        float(v) for k, v in dist.items()
                        if _broad_to_superpop(k) == sample_sp
                    )

        # Panel leg: can the percentile use a reference distribution for the SAMPLE's
        # super-pop? If the sample's super-pop has no precomputed distribution for this
        # score, the percentile falls back to a non-matching population -> panel_mismatch.
        panel_sp: str | None = None
        panel_mismatch = False
        if sample_sp:
            try:
                status = self.reference_data_status(pgs_id)
                avail = {str(s) for s in status.get("available_superpopulations", [])}
                if avail:
                    # No curve for the sample's population: name none. The percentile
                    # is not computed from any one fallback panel, so naming the
                    # alphabetically first population (AFR) would be false.
                    panel_sp = sample_sp if sample_sp in avail else None
                    panel_mismatch = sample_sp not in avail
            except Exception:  # noqa: BLE001 - panel context is best-effort
                panel_sp = None
        dev_mismatch = bool(
            sample_sp and (
                (dev_sp is not None and dev_sp != sample_sp)
                or (dev_frac is not None and dev_frac < 0.25)
            )
        )
        if sample_sp is None:
            level = "unknown"
        elif panel_mismatch and dev_mismatch:
            level = "both"
        elif panel_mismatch:
            level = "panel_mismatch"
        elif dev_mismatch:
            level = "dev_mismatch"
        else:
            level = "coherent"

        msgs = {
            "coherent": "Your inferred genetic ancestry matches this score's development "
            "population and the reference distribution, so its percentile should be "
            "reasonably calibrated for you.",
            "dev_mismatch": "This polygenic score was developed mainly in a different "
            "genetic-ancestry population than your inferred ancestry, so its percentile "
            "may be less accurate for you.",
            "panel_mismatch": "The reference distributions for this score do not include "
            "your inferred genetic-ancestry population, so any percentile shown is measured "
            "against another population and may be less accurate for you.",
            "both": "Both this score's development population and the reference "
            "distribution differ from your inferred genetic ancestry, so treat the "
            "percentile with caution.",
            "unknown": "Your genetic ancestry could not be inferred confidently, so "
            "ancestry coherence with this score cannot be assessed.",
        }
        return AncestryCoherence(
            level=level,
            sample_superpopulation=sample_sp,
            panel_ancestry=panel_sp,
            dev_ancestry=dev_sp,
            dev_sample_fraction=dev_frac,
            reliable=level in ("coherent", "unknown"),
            message=msgs[level],
        )

    def reference_individual_scores(
        self,
        pgs_id: str,
        superpopulation: str | None = None,
        panel: str = "1000g",
    ) -> pl.LazyFrame:
        """Per-individual reference PRS scores for a PGS ID.

        Reads the already-cached ``reference_scores/{panel}/{pgs_id}/scores.parquet``
        (produced by the reference-scoring pipeline) and returns one row per
        reference individual: ``iid``, ``superpopulation``, ``prs_score``. Unlike
        :meth:`reference_distributions` (aggregated mean/std/percentiles), this
        exposes the raw per-individual values needed to draw an empirical cohort
        histogram. **No recompute and no download** — purely the local cache.

        Args:
            pgs_id: PGS Catalog Score ID.
            superpopulation: Optional 1000G superpopulation filter (AFR/AMR/EAS/EUR/SAS).
            panel: Reference panel (default ``"1000g"``).

        Returns:
            LazyFrame of ``(iid, superpopulation, prs_score)``.

        Raises:
            FileNotFoundError: when the per-individual scores are not cached
                locally. They are produced by the reference-scoring pipeline
                (``prs reference score-batch``) and are **not** published to
                HuggingFace — only the aggregated distributions are. Use
                :meth:`reference_distributions` for summary statistics.
        """
        scores_path = (
            self._cache_dir / "reference_scores" / panel / pgs_id.upper() / "scores.parquet"
        )
        if not scores_path.exists():
            raise FileNotFoundError(
                f"No cached per-individual reference scores for {pgs_id} (panel={panel}) "
                f"at {scores_path}. These are produced by the reference-scoring pipeline "
                f"(prs reference score-batch) and are not published to HuggingFace; only "
                f"aggregated distributions are. Use reference_distributions() for summary stats."
            )
        lf = pl.scan_parquet(scores_path).select(
            pl.col("iid").cast(pl.Utf8),
            pl.col("superpop").cast(pl.Utf8).alias("superpopulation"),
            pl.col("score").cast(pl.Float64).alias("prs_score"),
        )
        if superpopulation is not None:
            lf = lf.filter(pl.col("superpopulation") == superpopulation)
        return lf

    def _attach_performance(self, result: PRSResult) -> None:
        """Populate ``result.performance`` from the best evaluation metric (F11)."""
        best_df = self.best_performance(pgs_id=result.pgs_id).collect()
        if best_df.height > 0:
            result.performance = _performance_info_from_row(best_df.row(0, named=True))

    def _reference_universe_path(self, genome_build: str = "GRCh38") -> Path | None:
        """Resolve the cached reference-allele universe parquet, pulling on miss.

        Mirrors the ``_load_chip_coverage`` lazy-pull pattern: looks under
        ``reference/`` locally; on a miss, pulls once from the catalog HF dataset.
        The filename is build-aware (GRCh38 unsuffixed, others ``_<build>``), so
        the universe is resolved for the same build the scores are computed in.
        Returns None when unavailable (e.g. offline first run, or the build is
        not published yet) so callers fall back to the un-resolved behaviour.
        """
        from just_prs.hf import (
    CURATION_FILES,
            ensure_panel_rows,
            pull_reference_allele_universe,
            reference_allele_universe_filename,
        )

        ref_dir = self._cache_dir / "reference"
        path = ref_dir / reference_allele_universe_filename(genome_build)
        if needs_pull(path):
            try:
                pull_reference_allele_universe(ref_dir, genome_build=genome_build)
            except Exception as exc:
                logger.debug("Reference-allele universe HF pull failed: %s", exc)
        if genome_build not in self._panel_rows_checked:
            # ``prepare_reference_universe`` reads the per-row panel table (#24) from beside the universe.
            self._panel_rows_checked.add(genome_build)
            ensure_panel_rows(ref_dir, genome_build, max_age_hours=_catalog_max_age_hours())
        return path if path.exists() else None

    def strand_flips_path(self, genome_build: str = "GRCh38") -> Path | None:
        """The published strand-flip table (#16) for a build, pulled from HF on a miss.

        ``<cache>/reference/strand_flips[_<build>].parquet`` (``hf.strand_flips_filename``),
        via ``hf.ensure_strand_flips``: pulled when missing or unreadable, and pulled
        again when HF holds a newer one, asked at most once per
        ``PRS_CATALOG_MAX_AGE_HOURS`` (the table grows with the catalog). HF is asked at
        most once per build and catalog instance, so a table that is not published yet
        costs one request, not one per score. Returns None when it is unavailable: then
        nothing flips, and an eliot message says so.
        """
        from just_prs.hf import ensure_strand_flips, strand_flips_filename

        ref_dir = self._cache_dir / "reference"
        path = ref_dir / strand_flips_filename(genome_build)
        if genome_build not in self._strand_flips_checked:
            self._strand_flips_checked.add(genome_build)
            ref_dir.mkdir(parents=True, exist_ok=True)
            ensure_strand_flips(ref_dir, genome_build, max_age_hours=_catalog_max_age_hours())
        if not needs_pull(path):
            return path
        log_message(
            message_type="prs_catalog:strand_flips_unavailable",
            genome_build=genome_build,
            path=str(path),
        )
        return None

    def resolve_strand_flips(
        self, strand_flips: StrandFlips | None, genome_build: str
    ) -> StrandFlips | None:
        """An explicit table wins; otherwise the published one, read once for a batch."""
        if strand_flips is not None:
            return strand_flips
        path = self.strand_flips_path(genome_build)
        return pl.read_parquet(path) if path is not None else None

    def prepare_reference_universe(
        self,
        genome_build: str = "GRCh38",
        *,
        reference_restoration: RestorationScope = True,
    ) -> ReferenceUniverse | None:
        """Parse the reference-allele universe once for reuse across many scores.

        Resolves (and HF-pulls on miss) the build-aware universe parquet, then
        parses it once into an in-memory :class:`ReferenceUniverse`. Pass the
        returned handle into :meth:`compute_prs` / :meth:`compute_prs_batch`
        (``reference_universe=``) so the ~34M-row universe is not re-parsed per
        score. ``reference_restoration`` selects the scope baked into the handle
        (``True`` = whole universe for WGS, a ``Chip`` for arrays). Returns
        ``None`` when restoration is off or the universe is unavailable.
        """
        if reference_restoration is False:
            return None
        path = self._reference_universe_path(genome_build)
        if path is None:
            return None
        from just_prs.prs import _normalize_restoration_scope

        scope = _normalize_restoration_scope(
            reference_restoration, self._cache_dir, genome_build
        )
        if scope is False:
            return None
        sub = scope if isinstance(scope, pl.LazyFrame) else None
        return prepare_reference_universe(path, genome_build=genome_build, scope=sub)

    # Panels tried (finest first) when picking the fine-population call for the
    # compact SampleAncestry summary.
    _FINE_PANEL_PRIORITY: tuple[str, ...] = ("aadr_ho", "hgdp_1kg", "1000g")

    def infer_sample_ancestry(
        self,
        genotypes_path: Path | str | None = None,
        *,
        genotypes_lf: pl.LazyFrame | None = None,
        panels: tuple[str, ...] = ("1000g", "hgdp_1kg"),
        sample_build: str | None = None,
        include_prive: bool = False,
        include_aadr: bool = False,
    ) -> SampleAncestry | None:
        """Compact :class:`SampleAncestry` summary for attaching to PRS results.

        Two complementary readouts from one VCF read: (1) the **super-population** comes
        from :meth:`infer_ancestry_consensus` at ``resolution="superpop"`` — the fused
        posterior over the canonical 5 super-pops is the label + confidence + informational
        ``mixture``; (2) the **fine population** comes from a separate population-resolution
        inference on the finest available panel (``_FINE_PANEL_PRIORITY``: ``aadr_ho`` when
        included, else HGDP, else 1000G), carrying its own confidence + soft distribution.
        Keeping the two separate is deliberate — fusing fine-label posteriors would not
        canonicalize to super-pops and would flatten the consensus. Returns ``None`` when
        the super-pop is UNKNOWN (no model available or coverage below the floor).
        """
        from just_prs import ancestry_adapter  # loads just-vcf: see just_prs.vcf

        genotypes_lf, sample_build = ancestry_adapter.ancestry_input(genotypes_path, genotypes_lf, sample_build)

        con = self.infer_ancestry_consensus(
            genotypes_lf=genotypes_lf, panels=panels, sample_build=sample_build,
            include_prive=include_prive, include_aadr=include_aadr, resolution="superpop",
        )
        if con.consensus_superpopulation == "UNKNOWN":
            return None

        # Fine population: finest panel that is actually in play.
        in_play = set(con.per_panel)
        fine_panel = next((p for p in self._FINE_PANEL_PRIORITY if p in in_play), None)
        fine_pop = fine_conf = fine_mix = None
        if fine_panel is not None:
            fine = self.infer_ancestry(
                genotypes_lf=genotypes_lf, panel=fine_panel,
                sample_build=sample_build, resolution="population",
            )
            if fine.fine_population:
                fine_pop, fine_conf, fine_mix = fine.fine_population, fine.confidence, fine.mixture
            else:
                fine_panel = None

        return SampleAncestry(
            superpopulation=con.consensus_superpopulation,
            confidence=con.confidence,
            fine_population=fine_pop,
            fine_confidence=fine_conf,
            fine_panel=fine_panel,
            fine_mixture=fine_mix,
            mixture=con.posterior or None,
            mixture_method="consensus",
            source="consensus",
            panels=list(con.per_panel.keys()),
            n_methods=len(con.methods),
        )

    @staticmethod
    def _check_strict_call(
        scoring_contract: ScoringContract | str,
        reference_restoration: RestorationScope,
        precomputed_policy: str,
    ) -> bool:
        """Validate a call's contract; True when it is strict.

        A strict call never takes a precomputed public result (they were scored under
        the default contract), so ``precomputed_policy="require"`` is refused.
        """
        contract = check_scoring_contract(scoring_contract, reference_restoration=reference_restoration)
        if contract is not ScoringContract.STRICT:
            return False
        if PrecomputedPolicy(precomputed_policy) is PrecomputedPolicy.REQUIRE:
            raise ValueError(
                "The strict scoring contract never uses a precomputed public result (those are "
                "scored under the default contract): pass precomputed_policy='off' or 'auto'."
            )
        return True

    def compute_prs(
        self,
        vcf_path: Path | str,
        pgs_id: str,
        genome_build: str = "GRCh38",
        genotype_input_mode: str = "auto",
        attach_performance: bool = False,
        genotypes_lf: pl.LazyFrame | None = None,
        reference_restoration: RestorationScope = False,
        reference_universe: ReferenceUniverse | None = None,
        sample_build: str | None = None,
        infer_ancestry: bool = False,
        ancestry_panels: tuple[str, ...] = ("1000g", "hgdp_1kg"),
        ancestry_include_prive: bool = False,
        ancestry_include_aadr: bool = False,
        precomputed_policy: str = PrecomputedPolicy.AUTO.value,
        strand_flips: StrandFlips | None = None,
        scoring_contract: ScoringContract | str = ScoringContract.DEFAULT,
    ) -> PRSResult:
        """Compute PRS for a VCF file against a single PGS score.

        Looks up trait_reported from cached metadata instead of making a REST API call.
        When ``attach_performance`` is True, also populates ``PRSResult.performance``
        with the best evaluation metric (F11). When ``genotypes_lf`` is provided, the
        pre-normalized genotype frame is reused instead of re-reading ``vcf_path`` — this
        is the single-score mirror of ``compute_prs_batch``, so a normalized Parquet can
        be reused *and* best performance attached in one call (F23). ``reference_restoration``
        (``True`` for WGS, a ``Chip`` for arrays, or ``False`` to disable) fills missing
        reference alleles from the precomputed REF universe (pulled from HF on cache miss)
        so absent loci recover coverage within the chosen scope. ``strand_flips`` overrides the
        published strand-flip table (#16, :meth:`strand_flips_path`), which is used by default;
        when it is not published nothing flips.
        """
        strict = self._check_strict_call(scoring_contract, reference_restoration, precomputed_policy)
        with start_action(
            action_type="prs_catalog:compute_prs",
            pgs_id=pgs_id,
            genome_build=genome_build,
        ):
            info = self.score_info_row(pgs_id)
            trait = info["trait_reported"] if info else None
            # Resolved before the lookup: a published result's fingerprint includes the
            # score's flip rows, read from the same <cache>/reference/ file.
            flips = self.resolve_strand_flips(strand_flips, genome_build)

            # A strict call is never answered from a precomputed public result: those
            # were scored under the default contract.
            result = (resolve_official_prs if not strict else _compute_only)(
                policy=precomputed_policy,
                pgs_id=pgs_id,
                genome_build=genome_build,
                vcf_path=vcf_path,
                genotypes_lf=genotypes_lf,
                reference_restoration=reference_restoration,
                genotype_input_mode=genotype_input_mode,
                cache_dir=self._cache_dir,
                scores_cache=self._cache_dir / "scores",
                compute=lambda: compute_prs(
                    vcf_path=vcf_path,
                    scoring_file=pgs_id,
                    genome_build=genome_build,
                    cache_dir=self._cache_dir / "scores",
                    pgs_id=pgs_id,
                    trait_reported=trait,
                    genotypes_lf=genotypes_lf,
                    genotype_input_mode=genotype_input_mode,
                    reference_restoration=reference_restoration,
                    reference_universe_path=(
                        self._reference_universe_path(genome_build)
                        if reference_restoration is not False and reference_universe is None
                        else None
                    ),
                    reference_universe=reference_universe,
                    sample_build=sample_build,
                    strand_flips=flips,
                    scoring_contract=scoring_contract,
                ),
            )
            if attach_performance:
                self._attach_performance(result)
            if infer_ancestry:
                result.sample_ancestry = self.infer_sample_ancestry(
                    vcf_path, genotypes_lf=genotypes_lf, panels=ancestry_panels,
                    sample_build=sample_build, include_prive=ancestry_include_prive,
                    include_aadr=ancestry_include_aadr,
                )
            return result

    def compute_prs_batch(
        self,
        vcf_path: Path | str,
        pgs_ids: list[str],
        genome_build: str = "GRCh38",
        genotype_input_mode: str = "auto",
        engine: str = "duckdb",
        genotypes_lf: pl.LazyFrame | None = None,
        memory_limit: str | None = None,
        attach_performance: bool = False,
        reference_restoration: RestorationScope = False,
        reference_universe: ReferenceUniverse | None = None,
        sample_build: str | None = None,
        infer_ancestry: bool = False,
        ancestry_panels: tuple[str, ...] = ("1000g", "hgdp_1kg"),
        ancestry_include_prive: bool = False,
        ancestry_include_aadr: bool = False,
        precomputed_policy: str = PrecomputedPolicy.AUTO.value,
        strand_flips: StrandFlips | None = None,
        scoring_contract: ScoringContract | str = ScoringContract.DEFAULT,
    ) -> "PRSBatchResult":
        """Compute PRS for a VCF file against multiple PGS scores.

        Memory-safe: uses DuckDB engine by default (spill-to-disk), runs
        gc.collect() after each score, continues on per-score errors, and
        auto-retries once on corrupt parquet caches. ``reference_restoration``
        (``True`` for WGS, a ``Chip`` for arrays, ``False`` to disable) fills
        missing reference alleles from the precomputed REF universe within the
        chosen scope (the universe is resolved once before the loop). The strand-flip
        table (``strand_flips``, else the published one) is read once as well.

        Uses cached metadata for trait lookup instead of per-score REST API calls.
        """
        import gc

        from just_prs.models import PRSBatchOutcome, PRSBatchResult
        from just_prs.prs import (
            PRSEngine,
            _assert_sample_build_matches,
            _is_corrupt_parquet_error,
            _remove_scoring_parquet_cache,
            compute_prs_duckdb,
        )

        # Refused before the universe is prepared or anything is fetched: inside the
        # loop a ValueError would be recorded as a per-score failure.
        strict = self._check_strict_call(scoring_contract, reference_restoration, precomputed_policy)
        # All scores share one sample/scoring build — guard once up front.
        _assert_sample_build_matches(sample_build, genome_build, "batch")

        resolved_engine = PRSEngine(engine)
        cache = self._cache_dir / "scores"
        # Parse the catalog-wide universe once (unless an injected handle was given)
        # so each per-score compute reuses the in-memory table instead of re-parsing.
        if reference_universe is None and reference_restoration is not False:
            reference_universe = self.prepare_reference_universe(
                genome_build, reference_restoration=reference_restoration
            )

        # The strand-flip table is read once for the whole batch (#16).
        flips = self.resolve_strand_flips(strand_flips, genome_build)

        with start_action(
            action_type="prs_catalog:compute_prs_batch",
            pgs_ids=pgs_ids,
            genome_build=genome_build,
            engine=engine,
        ):
            results: list[PRSResult] = []
            outcomes: list[PRSBatchOutcome] = []
            failed_ids: list[str] = []

            policy = PrecomputedPolicy.OFF if strict else PrecomputedPolicy(precomputed_policy)
            for pgs_id in pgs_ids:
                attempts = 1
                try:
                    if policy is not PrecomputedPolicy.OFF:
                        hit = lookup_precomputed_prs(
                            pgs_id=pgs_id,
                            genome_build=genome_build,
                            vcf_path=vcf_path,
                            genotypes_lf=genotypes_lf,
                            reference_restoration=reference_restoration,
                            genotype_input_mode=genotype_input_mode,
                            cache_dir=self._cache_dir,
                            scores_cache=cache,
                        )
                        if hit is not None:
                            results.append(hit)
                            outcomes.append(PRSBatchOutcome(
                                pgs_id=pgs_id, status="ok", attempts=attempts,
                            ))
                            continue
                        if policy is PrecomputedPolicy.REQUIRE:
                            raise FileNotFoundError(
                                f"No published PRS for {pgs_id} under the requested sample/profile"
                            )

                    info = self.score_info_row(pgs_id)
                    trait = info["trait_reported"] if info else None

                    if resolved_engine == PRSEngine.DUCKDB:
                        result = compute_prs_duckdb(
                            vcf_path=vcf_path,
                            scoring_file=pgs_id,
                            genome_build=genome_build,
                            cache_dir=cache,
                            pgs_id=pgs_id,
                            trait_reported=trait,
                            genotypes_parquet=str(vcf_path) if (genotypes_lf is None and str(vcf_path).endswith(".parquet")) else None,
                            genotypes_lf=genotypes_lf,
                            memory_limit=memory_limit,
                            genotype_input_mode=genotype_input_mode,
                            reference_restoration=reference_restoration,
                            reference_universe=reference_universe,
                            strand_flips=flips,
                            scoring_contract=scoring_contract,
                        )
                    else:
                        result = compute_prs(
                            vcf_path=vcf_path,
                            scoring_file=pgs_id,
                            genome_build=genome_build,
                            cache_dir=cache,
                            pgs_id=pgs_id,
                            trait_reported=trait,
                            genotypes_lf=genotypes_lf,
                            genotype_input_mode=genotype_input_mode,
                            reference_restoration=reference_restoration,
                            reference_universe=reference_universe,
                            strand_flips=flips,
                            scoring_contract=scoring_contract,
                        )

                    results.append(result)
                    outcomes.append(PRSBatchOutcome(
                        pgs_id=pgs_id, status="ok", attempts=attempts,
                    ))

                except Exception as exc:
                    if _is_corrupt_parquet_error(exc):
                        removed = _remove_scoring_parquet_cache(
                            pgs_id, cache, genome_build,
                        )
                        if removed:
                            attempts = 2
                            try:
                                log_message(
                                    message_type="prs_catalog:batch_cache_repair",
                                    pgs_id=pgs_id,
                                )
                                info = self.score_info_row(pgs_id)
                                trait = info["trait_reported"] if info else None
                                if resolved_engine == PRSEngine.DUCKDB:
                                    result = compute_prs_duckdb(
                                        vcf_path=vcf_path,
                                        scoring_file=pgs_id,
                                        genome_build=genome_build,
                                        cache_dir=cache,
                                        pgs_id=pgs_id,
                                        trait_reported=trait,
                                        genotypes_parquet=str(vcf_path) if (genotypes_lf is None and str(vcf_path).endswith(".parquet")) else None,
                                        genotypes_lf=genotypes_lf,
                                        memory_limit=memory_limit,
                                        genotype_input_mode=genotype_input_mode,
                                        reference_restoration=reference_restoration,
                                        reference_universe=reference_universe,
                                        strand_flips=flips,
                                        scoring_contract=scoring_contract,
                                    )
                                else:
                                    result = compute_prs(
                                        vcf_path=vcf_path,
                                        scoring_file=pgs_id,
                                        genome_build=genome_build,
                                        cache_dir=cache,
                                        pgs_id=pgs_id,
                                        trait_reported=trait,
                                        genotypes_lf=genotypes_lf,
                                        genotype_input_mode=genotype_input_mode,
                                        reference_restoration=reference_restoration,
                                        reference_universe=reference_universe,
                                        strand_flips=flips,
                                        scoring_contract=scoring_contract,
                                    )
                                results.append(result)
                                outcomes.append(PRSBatchOutcome(
                                    pgs_id=pgs_id, status="cache_repaired",
                                    attempts=attempts,
                                ))
                                gc.collect()
                                continue
                            except Exception as retry_exc:
                                log_message(
                                    message_type="prs_catalog:batch_retry_failed",
                                    pgs_id=pgs_id,
                                    error=str(retry_exc),
                                )
                                failed_ids.append(pgs_id)
                                outcomes.append(PRSBatchOutcome(
                                    pgs_id=pgs_id, status="failed",
                                    error=str(retry_exc), attempts=attempts,
                                ))
                                gc.collect()
                                continue

                    log_message(
                        message_type="prs_catalog:batch_score_failed",
                        pgs_id=pgs_id,
                        error=str(exc),
                    )
                    failed_ids.append(pgs_id)
                    outcomes.append(PRSBatchOutcome(
                        pgs_id=pgs_id, status="failed",
                        error=str(exc), attempts=attempts,
                    ))

                gc.collect()

            if attach_performance:
                for r in results:
                    self._attach_performance(r)

            # Ancestry is a sample-level property — infer once and share across results.
            if infer_ancestry and results:
                sample_anc = self.infer_sample_ancestry(
                    vcf_path, genotypes_lf=genotypes_lf, panels=ancestry_panels,
                    sample_build=sample_build, include_prive=ancestry_include_prive,
                    include_aadr=ancestry_include_aadr,
                )
                for r in results:
                    r.sample_ancestry = sample_anc

            return PRSBatchResult(
                results=results,
                outcomes=outcomes,
                n_total=len(pgs_ids),
                n_ok=len(results),
                n_failed=len(failed_ids),
                failed_ids=failed_ids,
            )

    def percentile(
        self,
        prs_score: float,
        pgs_id: str,
        ancestry: str = "EUR",
        mean: float = 0.0,
        std: float | None = None,
        panel: str = "1000g",
        karyotype: str | None = None,
        x_coding: str | None = None,
        statistics_basis: str = PercentileMethod.PUBLISHED_STATISTICS,
        panel_score: float | None = None,
    ) -> tuple[float | None, str]:
        """Estimate population percentile for a given PRS score.

        Thin back-compat wrapper around :meth:`percentile_full` returning only
        ``(percentile | None, method_label)``: a passed ``mean`` / ``std``, else the
        reference panel, else none. Published quantiles give a bracket, not a
        point, so they go through :meth:`percentile_full` alone. See :meth:`percentile_full` for the
        true z-score / reference mean-std and the coverage-aware reliability verdict.
        """
        res = self.percentile_full(
            prs_score, pgs_id, ancestry=ancestry, mean=mean, std=std, panel=panel,
            karyotype=karyotype, x_coding=x_coding, statistics_basis=statistics_basis, panel_score=panel_score,
        )
        return res.percentile, res.method

    def reference_curve_models_formula(self, pgs_id: str, panel: str = "1000g") -> bool:
        """Whether the reference curve of a PGS ID was scored with dominant / recessive rows modelled (#23).

        True only when the panel's quality row carries a non-null ``formula_terms_modelled``;
        a curve scored before #23 (no such column or value) summed those rows additively.
        """
        quality_path = self.percentiles_dir / f"{panel}_quality.parquet"
        if not quality_path.exists():
            return False
        try:
            if "formula_terms_modelled" not in pl.read_parquet_schema(quality_path):
                return False
            q = pl.scan_parquet(quality_path).filter(pl.col("pgs_id") == pgs_id).select("formula_terms_modelled").collect()
        except (OSError, pl.exceptions.PolarsError):
            return False
        return q.height > 0 and q["formula_terms_modelled"][0] is not None

    def _reference_match_rate(self, pgs_id: str, panel: str = "1000g") -> float | None:
        """Look up the reference panel's match rate for a PGS ID from quality data."""
        quality_path = self._cache_dir / "percentiles" / f"{panel}_quality.parquet"
        if not quality_path.exists():
            return None
        try:
            q = pl.scan_parquet(quality_path).filter(pl.col("pgs_id") == pgs_id).collect()
            if q.height > 0 and "match_rate" in q.columns:
                val = q.row(0, named=True).get("match_rate")
                return float(val) if val is not None else None
        except Exception:
            pass
        return None

    def percentile_full(
        self,
        prs_score: float,
        pgs_id: str,
        ancestry: str = "EUR",
        mean: float = 0.0,
        std: float | None = None,
        panel: str = "1000g",
        weight_mass_coverage: float | None = None,
        user_match_rate: float | None = None,
        karyotype: str | None = None,
        x_coding: str | None = None,
        statistics_basis: str = PercentileMethod.PUBLISHED_STATISTICS,
        quantiles: Sequence[tuple[float, float]] | None = None,
        panel_score: float | None = None,
    ) -> PercentileResult:
        """Estimate population percentile and expose the statistics behind it.

        Three-tier fallback (same as :meth:`percentile`):

        Tier 0 — Published quantiles (``quantiles``): an empirical bracket between the
            published levels (``published_quantiles``; :mod:`just_prs.quantile_bracket`),
            never a normal CDF. ``percentile`` stays None; ``percentile_lower`` /
            ``percentile_upper`` hold the bracket.
        Tier 1 — A mean/std passed explicitly (``std`` > 0): normal CDF over them,
            labelled by ``statistics_basis``: ``published_statistics`` (default, a
            publication's mean and SD) or ``theoretical`` (derived from allele
            frequencies by the caller).
        Tier 2 — Reference panel: look up (pgs_id, ancestry) in the pre-computed
            reference distributions pulled from just-dna-seq/prs-percentiles.
        Tier 3 — AUROC only: report the unsupported fallback without a percentile.
            Discrimination alone does not identify raw-score population mean/SD.

        A published reference (statistics or quantiles) describes the **full** score:
        when ``weight_mass_coverage`` is given and below 1 (one part in 10⁹ tolerated)
        it is withheld, not approximated (just-dna-format D12/D14), and the result
        carries no percentile, bracket or z-score.

        Unlike :meth:`percentile`, this returns the **true** ``z_score`` and the
        ``reference_mean`` / ``reference_std`` used — so callers no longer re-derive z
        by inverting the percentile (lossy at the 0/100 extremes). When
        ``weight_mass_coverage`` (C_wt) is supplied and below
        ``MIN_RELIABLE_WEIGHT_MASS_COVERAGE``, or when ``user_match_rate`` is far below
        the reference panel's match rate, the result is flagged ``reliable=False``
        with a caveat so a deflated low-coverage score can't emit an authoritative
        extreme percentile.

        Args:
            prs_score: The computed PRS value.
            pgs_id: PGS Catalog Score ID.
            ancestry: 1000G superpopulation code (AFR, AMR, EAS, EUR, SAS).
            mean: Population mean used when ``std`` is provided (Tier 2).
            std: Population SD. When provided (>0), uses it directly (Tier 2).
            panel: Reference panel identifier for Tier 1 lookup.
            weight_mass_coverage: Optional C_wt for the reliability verdict.
            user_match_rate: Fraction of scoring variants matched in the user's genome
                (0-1). Compared against the reference panel's match rate to detect
                coverage mismatch that makes the raw score incomparable to the
                reference distribution.
            karyotype: The sample's karyotype (``PRSResult.karyotype``). With it, or
                with ``x_coding``, Tier 1 reads the per-sex curves
                (:meth:`reference_distributions_by_sex`): XX the female curve, XY the
                male one, anything else both sexes; a score without non-PAR X or Y
                rows has only the both-sexes curve. Falls back to the legacy curve
                when the score has no curve there at all.
            x_coding: The coding the score was computed under
                (``PRSResult.x_coding``); default ``copies``.
            statistics_basis: What a passed ``mean`` / ``std`` are:
                ``published_statistics`` (default) or ``theoretical``.
            quantiles: Published ``(level, value)`` pairs, ``level`` a probability in
                [0, 1] (just-dna-format ``score_references`` rows with
                ``statistic = quantile``). A passed mean/std then still gives the
                z-score; the percentile is the bracket.
            panel_score: ``PRSResult.panel_score``: the score over only the rows the
                reference curves counted (#24). Used in place of ``prs_score`` against
                the reference panel, never against a passed mean/std or quantiles,
                which describe the full score.

        Returns:
            A :class:`PercentileResult`.
        """
        from just_prs.reference import ancestry_distribution_stats

        pct: float | None = None
        method = "unavailable"
        z: float | None = None
        ref_mean: float | None = None
        ref_std: float | None = None
        reference_sex: str | None = None
        reference_x_coding: str | None = None

        if quantiles is not None or (std is not None and std > 0):
            return published_percentile(
                prs_score,
                mean=mean,
                std=std,
                quantiles=quantiles,
                statistics_basis=statistics_basis,
                weight_mass_coverage=weight_mass_coverage,
            )
        _statistics_basis(statistics_basis)
        stats = None
        if karyotype is not None or x_coding is not None:
            by_sex = self.reference_distributions_by_sex(panel=panel)
            if by_sex is not None:
                reference_x_coding = XChromosomeCoding(x_coding or XChromosomeCoding.COPIES).value
                # A score with no non-PAR X or Y rows has only the both-sexes curve.
                for reference_sex in dict.fromkeys([reference_curve_sex(karyotype), "all"]):
                    stats = ancestry_distribution_stats(
                        pgs_id,
                        ancestry,
                        by_sex.filter(
                            (pl.col("sex") == reference_sex) & (pl.col("x_coding") == reference_x_coding)
                        ),
                    )
                    if stats is not None:
                        break
                if stats is None:
                    reference_sex = reference_x_coding = None
        if stats is None:
            ref_lf = self.reference_distributions(panel=panel)
            stats = ancestry_distribution_stats(pgs_id, ancestry, ref_lf)
        if stats is None:
            self._refresh_reference_distributions(panel=panel)
            ref_lf = self.reference_distributions(panel=panel)
            stats = ancestry_distribution_stats(pgs_id, ancestry, ref_lf)
        if stats is not None:
            ref_mean, ref_std = stats
            z = ((prs_score if panel_score is None else panel_score) - ref_mean) / ref_std
            pct = round(_norm_cdf(z) * 100.0, 2)
            method = "reference_panel"
        else:
            best_df = self.best_performance(pgs_id=pgs_id).collect()
            if best_df.height > 0:
                auroc = best_df.row(0, named=True).get("auroc_estimate")
                if auroc is not None and 0.5 < float(auroc) < 1.0:
                    # AUROC describes discrimination, not the location or scale
                    # of this raw score. It cannot supply population calibration.
                    method = "auroc_approx"

        reliable = pct is not None
        caveat = "" if reliable else (
            "AUROC alone does not establish the raw-score population mean or SD; "
            "no calibrated population percentile is available."
            if method == "auroc_approx" else
            "No reference distribution or explicit population mean/SD is available."
        )
        if (
            pct is not None
            and weight_mass_coverage is not None
            and weight_mass_coverage < MIN_RELIABLE_WEIGHT_MASS_COVERAGE
        ):
            reliable = False
            caveat = (
                f"Only {weight_mass_coverage * 100:.0f}% of this score's effect-weight mass "
                f"was matched in this genome (C_wt). The percentile is likely a low-coverage "
                f"artifact, not an authoritative population position."
            )

        if reliable and pct is not None and user_match_rate is not None and method == "reference_panel":
            ref_mr = self._reference_match_rate(pgs_id, panel=panel)
            if ref_mr is not None and ref_mr > 0:
                coverage_ratio = user_match_rate / ref_mr
                if coverage_ratio < 0.5:
                    reliable = False
                    caveat = (
                        f"Your genome matched {user_match_rate * 100:.0f}% of scoring variants "
                        f"vs {ref_mr * 100:.0f}% in the reference panel. "
                        f"The scores are on different scales and the percentile is not meaningful."
                    )

        # Echo the reference-panel ancestry/panel actually used (F19) — only the
        # reference_panel method draws on a named superpopulation distribution.
        used_ancestry = ancestry.upper() if method == "reference_panel" else None
        used_panel = panel if method == "reference_panel" else None

        return PercentileResult(
            percentile=pct,
            method=method,
            z_score=z,
            reference_mean=ref_mean,
            reference_std=ref_std,
            ancestry=used_ancestry,
            panel=used_panel,
            reliable=reliable,
            caveat=caveat,
            reference_sex=reference_sex if method == "reference_panel" else None,
            reference_x_coding=reference_x_coding if method == "reference_panel" else None,
        )

    def absolute_risk_from_score(
        self,
        pgs_id: str,
        score: float,
        ancestry: str = "EUR",
        sex: str | None = None,
        weight_mass_coverage: float | None = None,
        panel: str = "1000g",
        panel_score: float | None = None,
    ) -> AbsoluteRiskBundle:
        """Chain a raw PRS score to an absolute-risk bundle (F12 convenience).

        Resolves the percentile via :meth:`percentile_full` (using the **true**
        z-score, not a percentile inversion) and feeds that z into
        :meth:`absolute_risk_bundle`. Returns an empty bundle if no percentile /
        z-score could be derived, or the calibration is flagged unreliable. Pass
        ``PRSResult.panel_score`` as ``panel_score``, as for :meth:`percentile_full`.
        """
        pr = self.percentile_full(
            score, pgs_id, ancestry=ancestry, panel=panel,
            weight_mass_coverage=weight_mass_coverage, panel_score=panel_score,
        )
        if not pr.reliable or pr.z_score is None:
            return AbsoluteRiskBundle()
        return self.absolute_risk_bundle(
            pgs_id, pr.z_score, sex=sex, selected_ancestry=ancestry,
        )

    def prevalence_table(self) -> pl.LazyFrame:
        """Return the prevalence LazyFrame, loading from cache or HF on first access.

        Falls back to an empty LazyFrame if the prevalence parquet is not available.
        """
        if self._prevalence_lf is not None:
            return self._prevalence_lf

        local = self.metadata_dir / "trait_prevalence.parquet"
        if local.exists():
            self._prevalence_lf = pl.scan_parquet(local)
            return self._prevalence_lf

        from just_prs.prevalence import pull_prevalence_from_hf

        pulled = pull_prevalence_from_hf(self.metadata_dir)
        if pulled is not None and local.exists():
            self._prevalence_lf = pl.scan_parquet(local)
            return self._prevalence_lf

        from just_prs.prevalence import _PREVALENCE_SCHEMA

        self._prevalence_lf = pl.LazyFrame(schema=_PREVALENCE_SCHEMA)
        return self._prevalence_lf

    def heritability_table(self) -> pl.LazyFrame:
        """Return the heritability LazyFrame, loading from cache or HF on first access.

        Contains multiple rows per EFO ID (one per ancestry × source × method).
        Falls back to an empty LazyFrame if the heritability parquet is not available.
        """
        if self._heritability_lf is not None:
            return self._heritability_lf

        local = self.metadata_dir / "trait_heritability.parquet"
        if local.exists():
            self._heritability_lf = pl.scan_parquet(local)
            return self._heritability_lf

        from just_prs.heritability import pull_heritability_from_hf, _HERITABILITY_SCHEMA

        pulled = pull_heritability_from_hf(self.metadata_dir)
        if pulled is not None and local.exists():
            self._heritability_lf = pl.scan_parquet(local)
            return self._heritability_lf

        self._heritability_lf = pl.LazyFrame(schema=_HERITABILITY_SCHEMA)
        return self._heritability_lf

    def heritability_for_trait(
        self,
        efo_ids: list[str],
        ancestry: str | None = None,
    ) -> list[dict]:
        """Look up heritability estimates for given EFO trait IDs.

        Returns all matching rows as dicts with keys: h2_liability, h2_observed,
        ancestry, source, confidence, source_detail, method.

        Args:
            efo_ids: List of EFO trait IDs to look up.
            ancestry: If provided, filter to this ancestry only.

        Returns:
            List of dicts, one per matching heritability estimate.
        """
        table, expanded = self._risk_metadata_with_aliases("heritability", efo_ids)
        return [
            dict(row) for row in table.rows(expanded)
            if ancestry is None or row.get("ancestry") == ancestry
        ]

    def _risk_table(self, name: str, *, allow_network: bool = True) -> TraitMetadataIndex:
        key = ("risk", name)
        cached = self._derived.get(key)
        if cached is not None:
            return cast(TraitMetadataIndex, cached)
        path = self.metadata_dir / f"trait_{name}.parquet"
        if not path.is_file():
            if not allow_network:
                # Never publish a temporary miss as the live library's table.
                return self._cached(("empty_risk",), lambda: TraitMetadataIndex(
                    pl.DataFrame(schema={"efo_id": pl.String})
                ))
            load = self.prevalence_table if name == "prevalence" else self.heritability_table
            self._cached(("pull_risk", name), load, retain=False)

        def build() -> TraitMetadataIndex:
            self._track_local_file(path)
            if path.is_file():
                return TraitMetadataIndex(pl.read_parquet(path))
            return TraitMetadataIndex(pl.DataFrame(schema={"efo_id": pl.String}))

        return self._cached(key, build)

    def _extend_risk_table(self, name: str, enrich: Callable[[pl.DataFrame], pl.DataFrame]) -> None:
        """Rebase concurrent alias additions on the latest local snapshot."""
        while True:
            table = self._risk_table(name, allow_network=False)
            if not table.frame.height:
                return
            enriched = enrich(table.frame)
            if enriched.height <= table.frame.height:
                return
            index = TraitMetadataIndex(enriched)
            path = self.metadata_dir / f"trait_{name}.parquet"
            with self._cache_lock:
                if self._derived.get(("risk", name)) is not table:
                    continue
                _atomic_write_parquet(enriched, path)
                self._track_local_file(path)
                if name == "heritability":
                    self._heritability_lf = enriched.lazy()
                else:
                    self._prevalence_lf = enriched.lazy()
                self._derived[("risk", name)] = index
                return

    def _build_risk_aliases(self, name: str) -> None:
        self._extend_risk_table(name, lambda frame: enrich_with_trait_aliases(
            frame, cache_dir=self.raw_metadata_dir / "ontology_xrefs", allow_network=False,
        ))

    def _icd_mapping(self, *, allow_network: bool, timeout: float = 60.0) -> dict[str, str]:
        path = self.raw_metadata_dir / "heritability" / "efo_ukb_mappings.parquet"
        if ("icd_mapping",) not in self._derived and not path.exists():
            if not allow_network:
                return {}
            from just_prs.heritability import download_efo_ukb_mappings

            self._cached(("pull_mapping",), lambda: download_efo_ukb_mappings(path, timeout=timeout), retain=False)
        return self._cached(("icd_mapping",), lambda: icd10_to_efo_map(pl.read_parquet(path)))

    def _fetch_xrefs(self, trait_id: str, timeout: float) -> None:
        # Share the network step across both risk tables and all live callers.
        def fetch() -> None:
            cached_trait_xrefs(
                trait_id, self.raw_metadata_dir / "ontology_xrefs", allow_network=True, timeout=timeout,
            )

        self._cached(("ols", trait_id), fetch)

    def _resolve_icd_alias(self, name: str, trait_id: str, allow_network: bool) -> None:
        table = self._risk_table(name, allow_network=False)
        mapping = self._icd_mapping(allow_network=allow_network)
        if not mapping or not table.efo_ids:
            return
        if allow_network:
            self._fetch_xrefs(trait_id, 10.0)
        aliases = requested_icd_aliases(
            [trait_id], table.efo_ids, mapping,
            self.raw_metadata_dir / "ontology_xrefs", allow_network=False,
        )
        if aliases:
            self._extend_risk_table(name, lambda frame: add_icd_aliases(frame, aliases))

    def start_alias_warmup(self) -> Thread | None:
        """After selector readiness, give missing ontology terms one bounded background pass."""
        cache = self._derived
        if ("risk_traits",) not in cache or ("risk", "prevalence") not in cache:
            return None

        def start() -> Thread:
            thread = Thread(target=self._warm_missing_aliases, name="prs-ontology", daemon=True)
            thread.start()
            return thread

        return self._cached(("alias_warmup",), start)

    def _warm_missing_aliases(self) -> None:
        """Stop scheduling requests after 15 seconds and limit each request to two seconds."""
        deadline = time.monotonic() + 15.0
        checked: set[str] = set()
        try:
            mapping = self._icd_mapping(allow_network=True, timeout=2.0)
            if not mapping:
                return
            traits = self._cached(("risk_traits",), self._build_risk_traits)
            tables = [self._risk_table(name, allow_network=False) for name in ("prevalence", "heritability")]
            requested = dict.fromkeys(
                term for raw in traits.values() for part in (raw or "").split(",")
                if (term := normalize_trait_id(part)) and not term.startswith("EFO_") and trait_iri(term)
            )
            for term in requested:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if any(t.efo_ids and t.expand([term]) == [term] for t in tables):
                    self._fetch_xrefs(term, min(remaining, 2.0))
                    checked.add(term)
        except Exception as exc:
            log_message(message_type="prs_catalog:alias_warmup_failed", error=str(exc))
        finally:
            # Reread only ICD answers. Local EFO expansion, indexes, and all UI
            # projections are still valid. A page miss must never mask a new hit.
            with self._cache_lock:
                for term in checked:
                    for name in ("prevalence", "heritability"):
                        key = ("icd_alias", name, term, False)
                        self._derived.pop(key, None)
                        self._pending.pop(key, None)

    def _risk_metadata_with_aliases(
        self, name: str, trait_ids: list[str], *, allow_network: bool = True,
    ) -> tuple[TraitMetadataIndex, list[str]]:
        """Try direct matches, then local EFO aliases, then the permitted ICD source."""
        requested = [value for raw in trait_ids if (value := normalize_trait_id(raw)) is not None]
        table = self._risk_table(name, allow_network=allow_network)
        expanded = table.expand(requested)
        non_efo = [value for value in requested if not value.startswith("EFO_")]
        if not non_efo or not table.frame.height or set(expanded) != set(requested):
            return table, expanded

        self._cached(("risk_aliases", name), lambda: self._build_risk_aliases(name))
        current = self._risk_table(name, allow_network=False)
        if current is not table:
            expanded = current.expand(requested)
            if set(expanded) != set(requested):
                return current, expanded
        for trait_id in non_efo:
            self._cached(
                ("icd_alias", name, trait_id, allow_network),
                lambda: self._resolve_icd_alias(name, trait_id, allow_network),
            )
        latest = self._risk_table(name, allow_network=False)
        return latest, expanded if latest is current else latest.expand(requested)

    def _risk_lookup(
        self, key: str, build: Callable[[], dict], filename: str, id_col: str, allow_network: bool,
    ) -> dict:
        """On cold page reads bypass even an in-flight full metadata bootstrap."""
        cached = self._derived.get((key,))
        if cached is not None:
            return cast(dict, cached)
        if allow_network:
            return self._cached((key,), build)
        path = self.metadata_dir / filename
        if not path.exists():
            return {}

        def local() -> dict:
            if key == "risk_traits":
                return dict(pl.read_parquet(path, columns=["pgs_id", "trait_efo_id"]).iter_rows())
            frame = pl.read_parquet(path)
            return frame.rows_by_key(id_col, named=True, unique=True) if id_col in frame.columns else {}

        return self._cached(("local_risk", key), local)

    def _build_risk_traits(self) -> dict[str, str | None]:
        # Risk needs only the raw score-to-trait link, including quarantined
        # scores. Do not load development ancestry or curation per result.
        return dict(self._ensure_scores().select("pgs_id", "trait_efo_id").collect().iter_rows())

    def _risk_trait_ids(self, pgs_id: str, *, allow_network: bool = True) -> list[str]:
        traits = self._risk_lookup("risk_traits", self._build_risk_traits, "scores.parquet", "pgs_id", allow_network)
        raw = traits.get(pgs_id.upper())
        return [] if raw is None else [item.strip() for item in str(raw).split(",")]

    @staticmethod
    def _several_traits(efo_ids: list[str]) -> bool:
        """True when the score's ``trait_efo_id`` names several traits; the lookups match the first only."""
        return names_several_traits(",".join(efo_ids))

    def _risk_effects(self) -> dict[str, dict[str, Any]]:
        return self._best_performance_frame().rows_by_key("pgs_id", named=True, unique=True)

    def _risk_publications(self) -> dict[str, dict[str, Any]]:
        pubs = self._publications_frame()
        return {} if pubs is None else pubs.rows_by_key("pgp_id", named=True, unique=True)

    def _risk_effect(
        self, pgs_id: str, *, allow_network: bool = True,
    ) -> tuple[float | None, float | None, str | None]:
        best = self._risk_lookup(
            "risk_effects", self._risk_effects, "best_performance.parquet", "pgs_id", allow_network,
        ).get(pgs_id, {})
        odds = best.get("or_estimate")
        auroc = best.get("auroc_estimate")
        pgp_id = best.get("pgp_id")
        citation = None
        if pgp_id is not None:
            pub = self._risk_lookup(
                "risk_publications", self._risk_publications, "publications.parquet", "pgp_id", allow_network,
            ).get(pgp_id)
            if pub is not None:
                authors = pub.get("authors")
                parts = [str(authors).split(",")[0].strip() if authors else ""]
                if pub.get("journal"):
                    parts.append(str(pub["journal"]))
                if pub.get("pmid") is not None:
                    parts.append(f"PMID: {pub['pmid']}")
                citation = ", ".join(part for part in parts if part)
        return (
            float(odds) if odds is not None else None,
            float(auroc) if auroc is not None else None,
            citation,
        )

    @staticmethod
    def _prevalence_rows(
        table: TraitMetadataIndex, ids: list[str], sex: str | None,
    ) -> list[dict[str, Any]]:
        """Prevalence rows of these traits that apply to a person of *sex*.

        A row for one sex never stands in for the other or for an unknown sex
        (#22); up to 0.12.20 it did, when it was the only one.
        """
        from just_prs.absolute_risk import prevalence_applies_to_sex

        return [row for row in table.rows(ids) if prevalence_applies_to_sex(row.get("sex"), sex)]

    def absolute_risk_bundle(
        self,
        pgs_id: str,
        z_score: float,
        sex: str | None = None,
        selected_ancestry: str | None = None,
        *, allow_network: bool = True,
    ) -> AbsoluteRiskBundle:
        """Compute ALL available absolute risk estimates for a PGS score.

        Runs every method for which input data exists:
        - OR-per-SD (from PGS Catalog best_performance)
        - AUC-bivariate (from PGS Catalog best_performance)
        - h²-liability (for each ancestry/source in heritability table)

        Returns an AbsoluteRiskBundle with all estimates, a best pick, and
        agreement information. Returns an empty bundle if prevalence is unavailable.

        Args:
            pgs_id: PGS Catalog Score ID.
            z_score: PRS z-score (SDs from population mean).
            sex: ``male`` or ``female``. Without it, a trait whose population prevalence is
                for one sex only gets no absolute figure (status ``withheld_sex_specific``).
            allow_network: False for local-only dashboard reads, including ontology aliases.
            selected_ancestry: Preferred 1000G superpopulation (e.g. ``EUR``)
                for prevalence-row choice and h² estimate order.

        Returns:
            AbsoluteRiskBundle with all available estimates.
        """
        from just_prs.absolute_risk import (
            WITHHELD_CAVEAT,
            estimate_all_absolute_risks,
            is_population_prevalence,
            odds_ratio_vs_average,
            prevalence_basis_text,
        )
        from just_prs.trait_summary import prefer_prevalence_row, sort_by_selected_ancestry

        efo_ids = self._risk_trait_ids(pgs_id, allow_network=allow_network)
        if not efo_ids:
            return AbsoluteRiskBundle()

        prev, expanded_efo_ids = self._risk_metadata_with_aliases("prevalence", efo_ids, allow_network=allow_network)
        if not prev.frame.height or not expanded_efo_ids:
            return AbsoluteRiskBundle(
                heritability_status="table_unavailable",
                heritability_detail="Risk metadata tables are unavailable or empty.",
                heritability_trait_ids=efo_ids,
            )

        prev_rows = self._prevalence_rows(prev, expanded_efo_ids, sex)
        # Another sex's population figure, where nothing better applies to this person (#22).
        other_sex_row: dict[str, Any] | None = None
        if not any(is_population_prevalence(row.get("prevalence_type")) for row in prev_rows):
            other_sex_row = next(
                (row for row in prev.rows(expanded_efo_ids) if row.get("sex")
                 and is_population_prevalence(row.get("prevalence_type"))), None,
            )
            if other_sex_row is not None:
                prev_rows = [other_sex_row]
        if not prev_rows:
            return AbsoluteRiskBundle(
                heritability_status="not_checked",
                heritability_detail="No prevalence metadata matched this trait, so absolute risk could not be estimated.",
                heritability_trait_ids=expanded_efo_ids,
            )

        prev_row = prefer_prevalence_row(prev_rows, selected_ancestry) or prev_rows[0]
        prevalence = prev_row.get("prevalence")
        if prevalence is None or prevalence <= 0 or prevalence >= 1.0:
            return AbsoluteRiskBundle()

        prevalence_source = prev_row.get("source", "")
        # No default: a row that does not say what its prevalence is gets no absolute figure (#19).
        prevalence_type = prev_row.get("prevalence_type")
        prev_confidence = prev_row.get("confidence", "moderate")

        or_estimate, auroc_estimate, effect_citation = self._risk_effect(pgs_id, allow_network=allow_network)

        h2, expanded_h2_ids = self._risk_metadata_with_aliases("heritability", efo_ids, allow_network=allow_network)
        # Preserve the first row for each estimate even when both an alias
        # and its canonical ID match.
        dedupe = ("canonical_efo_id", "source", "ancestry", "method", "h2_liability")
        seen: set[tuple[object, ...]] = set()
        h2_estimates: list[dict] = []
        for h2_row in h2.rows(expanded_h2_ids):
            key = tuple(h2_row.get(column) for column in dedupe)
            if key in seen:
                continue
            seen.add(key)
            h2_lia = h2_row.get("h2_liability")
            if h2_lia is not None and h2_lia > 0:
                h2_estimates.append({
                    "h2_liability": h2_lia,
                    "ancestry": h2_row.get("ancestry"),
                    "source": h2_row.get("source", ""),
                    "confidence": h2_row.get("confidence", "moderate"),
                    "source_detail": h2_row.get("source_detail", ""),
                })
        h2_estimates = sort_by_selected_ancestry(
            h2_estimates,
            selected_ancestry,
            label_key="ancestry",
        )

        if not h2.frame.height:
            heritability_status = "table_unavailable"
            heritability_detail = "Heritability metadata is unavailable, so no h²-liability method could be computed."
        elif h2_estimates:
            heritability_status = "used"
            heritability_detail = f"Used {len(h2_estimates)} mapped h²-liability estimate(s)."
        else:
            heritability_status = "no_mapped_h2"
            heritability_detail = (
                "No mapped h²-liability estimate is available for this trait. "
                "The app checked exact trait IDs and ontology aliases."
            )

        base_caveats: list[str] = []
        if not is_population_prevalence(prevalence_type):
            base_caveats.append(WITHHELD_CAVEAT)
        base_caveats.append("This is an estimate, not a clinical diagnosis")

        # One trait's prevalence is not that of a score mapped to several ("age at diagnosis|diabetes").
        several_traits = self._several_traits(efo_ids) and is_population_prevalence(prevalence_type)
        if other_sex_row is not None or several_traits:
            odds = odds_ratio_vs_average(z_score, or_per_sd=or_estimate, auroc=auroc_estimate)
            bundle = AbsoluteRiskBundle(
                status=(
                    AbsoluteRiskStatus.WITHHELD_SEVERAL_TRAITS if several_traits
                    else AbsoluteRiskStatus.WITHHELD_SEX_SPECIFIC
                ),
                odds_ratio_vs_average=round(odds[0], 6) if odds is not None else None,
                odds_ratio_method=odds[1] if odds is not None else None,
                prevalence_type=prevalence_type,
                prevalence_source=prevalence_source,
            )
        else:
            bundle = estimate_all_absolute_risks(
                z_score=z_score,
                prevalence=prevalence,
                or_estimate=or_estimate,
                auroc_estimate=auroc_estimate,
                h2_estimates=h2_estimates if h2_estimates else None,
                prevalence_source=prevalence_source,
                prevalence_type=prevalence_type,
                confidence=prev_confidence,
                effect_size_citation=effect_citation,
                caveats=base_caveats,
            )
        bundle.heritability_status = heritability_status
        bundle.heritability_detail = heritability_detail
        bundle.heritability_trait_ids = expanded_h2_ids
        bundle.heritability_values = h2_estimates
        bundle.prevalence_source_detail = prev_row.get("source_detail")
        bundle.prevalence_sex = prev_row.get("sex")
        bundle.prevalence_age_range = prev_row.get("age_range")
        if bundle.estimates:
            bundle.prevalence_basis = prevalence_basis_text(
                prevalence_type, bundle.prevalence_sex, bundle.prevalence_age_range,
            )
        return bundle

    def absolute_risk(
        self,
        pgs_id: str,
        z_score: float,
        sex: str | None = None,
        *, allow_network: bool = True,
    ) -> AbsoluteRisk | None:
        """Estimate absolute disease risk for a given PGS score and z-score.

        Joins scores -> best_performance -> prevalence and calls the risk
        estimator. Returns None if required data (prevalence, effect size)
        is unavailable, or the trait's prevalence is a study's share of cases
        rather than a population prevalence (#19; ``absolute_risk_bundle``
        says which, and still gives the odds ratio against the average person).

        Args:
            pgs_id: PGS Catalog Score ID.
            z_score: PRS z-score (SDs from population mean).
            sex: 'male' or 'female'. Without it a prevalence for one sex only gives None.
            allow_network: False to consult only local metadata.

        Returns:
            AbsoluteRisk model or None if estimation is not possible.
        """
        from just_prs.absolute_risk import estimate_absolute_risk
        from just_prs.trait_summary import prefer_prevalence_row

        efo_ids = self._risk_trait_ids(pgs_id, allow_network=allow_network)
        if not efo_ids:
            return None

        # The single-estimate API historically uses exact IDs and the first match.
        table = self._risk_table("prevalence", allow_network=allow_network)
        prev_rows = self._prevalence_rows(table, efo_ids, sex)
        if not prev_rows or self._several_traits(efo_ids):
            return None
        prev_row = prefer_prevalence_row(prev_rows, None) or prev_rows[0]
        prevalence = prev_row.get("prevalence")
        if prevalence is None or prevalence <= 0 or prevalence >= 1.0:
            return None

        prevalence_source = prev_row.get("source", "")
        # No default: a row that does not say what its prevalence is gets no absolute figure (#19).
        prevalence_type = prev_row.get("prevalence_type")
        confidence = prev_row.get("confidence", "moderate")

        or_estimate, auroc_estimate, effect_citation = self._risk_effect(pgs_id, allow_network=allow_network)

        caveats = ["This is an estimate, not a clinical diagnosis"]

        return estimate_absolute_risk(
            z_score=z_score,
            prevalence=prevalence,
            or_estimate=or_estimate,
            auroc_estimate=auroc_estimate,
            prevalence_source=prevalence_source,
            prevalence_type=prevalence_type,
            confidence=confidence,
            effect_size_citation=effect_citation,
            caveats=caveats,
        )

    def reference_data_status(
        self,
        pgs_id: str,
        panel: str = "1000g",
        refresh_on_miss: bool = True,
    ) -> dict[str, object]:
        """Return availability/source status for precomputed reference percentiles.

        This reports whether a PGS ID has precomputed reference distributions in
        the panel file, which superpopulations are available, and where the panel
        file was resolved from (local cache, HF sync, or unavailable).
        """
        lf = self.reference_distributions(panel=panel)
        rows = (
            lf.filter(pl.col("pgs_id") == pgs_id)
            .select("superpopulation")
            .collect()
        )
        if rows.height == 0 and refresh_on_miss:
            self._refresh_reference_distributions(panel=panel)
            lf = self.reference_distributions(panel=panel)
            rows = (
                lf.filter(pl.col("pgs_id") == pgs_id)
                .select("superpopulation")
                .collect()
            )
        superpops: list[str] = []
        if rows.height > 0:
            superpops = sorted(set(rows["superpopulation"].to_list()))
        source_code = self._ref_dist_source.get(panel, "unknown")
        source_label = {
            "hf_sync": "HuggingFace prs-percentiles",
            "local_cache": "local percentiles cache",
            "local_legacy_cache": "local legacy percentiles cache",
            "unavailable": "no reference distributions file",
        }.get(source_code, "unknown")
        issue_path = self.percentiles_dir / f"{panel}_distribution_quality_issues.parquet"
        audit_warning_count = 0
        audit_error_count = 0
        audit_issues: list[str] = []
        audit_status = "not available"
        if issue_path.exists():
            issue_df = pl.read_parquet(issue_path)
            pgs_issues = issue_df.filter(pl.col("pgs_id") == pgs_id)
            audit_warning_count = pgs_issues.filter(pl.col("severity") == "WARN").height
            audit_error_count = pgs_issues.filter(pl.col("severity") == "ERROR").height
            if pgs_issues.height > 0:
                audit_issues = sorted(set(pgs_issues["issue"].to_list()))
            audit_status = (
                "error" if audit_error_count > 0 else
                "warning" if audit_warning_count > 0 else
                "pass"
            )
        return {
            "has_reference_data": len(superpops) > 0,
            "available_superpopulations": superpops,
            "source_code": source_code,
            "source_label": source_label,
            "panel": panel,
            "audit_status": audit_status,
            "audit_warning_count": audit_warning_count,
            "audit_error_count": audit_error_count,
            "audit_issues": audit_issues,
        }


def _statistics_basis(statistics_basis: str) -> PercentileMethod:
    basis = PercentileMethod(statistics_basis)
    if basis not in (PercentileMethod.PUBLISHED_STATISTICS, PercentileMethod.THEORETICAL):
        raise ValueError(
            f"statistics_basis must be 'published_statistics' or 'theoretical', not {basis!r}"
        )
    return basis


def published_percentile(
    prs_score: float,
    *,
    mean: float = 0.0,
    std: float | None = None,
    quantiles: Sequence[tuple[float, float]] | None = None,
    statistics_basis: str = PercentileMethod.PUBLISHED_STATISTICS,
    weight_mass_coverage: float | None = None,
) -> PercentileResult:
    """Tiers 0 and 1 of :meth:`PRSCatalog.percentile_full`: a score against stated values.

    Pure: it reads no catalog, so a module reader (A5) places a model's score against the
    module's own published references without one. ``quantiles`` give a bracket
    (``published_quantiles``), else ``std`` > 0 a normal CDF labelled by
    ``statistics_basis``. A published reference describes the full score, so a
    ``weight_mass_coverage`` below 1 (one part in 10⁹ tolerated) withholds it; a
    ``theoretical`` one below ``MIN_RELIABLE_WEIGHT_MASS_COVERAGE`` is marked unreliable.
    """
    basis = _statistics_basis(statistics_basis)
    pct: float | None = None
    z: float | None = None
    ref_mean: float | None = None
    ref_std: float | None = None
    bracket: QuantileBracket | None = None
    if quantiles is not None:
        bracket = quantile_bracket(prs_score, quantiles)
        method = PercentileMethod.PUBLISHED_QUANTILES
        if std is not None and std > 0:
            z = (prs_score - mean) / std
            ref_mean, ref_std = mean, std
    elif std is not None and std > 0:
        z = (prs_score - mean) / std
        pct = round(_norm_cdf(z) * 100.0, 2)
        method = basis
        ref_mean, ref_std = mean, std
    else:
        raise ValueError("published_percentile needs quantiles or a positive std")

    published = method in (
        PercentileMethod.PUBLISHED_STATISTICS, PercentileMethod.PUBLISHED_QUANTILES,
    )
    if (
        published
        and weight_mass_coverage is not None
        and not strict_coverage_is_full(weight_mass_coverage)
    ):
        return PercentileResult(
            method=method,
            reference_mean=ref_mean,
            reference_std=ref_std,
            reliable=False,
            caveat=(
                f"Only {weight_mass_coverage * 100:.1f}% of this score's effect-weight mass "
                "was matched in this genome. A published reference (mean, SD, quantiles) "
                "describes the full score, so it is withheld from this partial sum."
            ),
        )
    reliable = True
    caveat = ""
    if (
        pct is not None
        and weight_mass_coverage is not None
        and weight_mass_coverage < MIN_RELIABLE_WEIGHT_MASS_COVERAGE
    ):
        reliable = False
        caveat = (
            f"Only {weight_mass_coverage * 100:.0f}% of this score's effect-weight mass "
            f"was matched in this genome (C_wt). The percentile is likely a low-coverage "
            f"artifact, not an authoritative population position."
        )
    return PercentileResult(
        percentile=pct,
        method=method,
        percentile_lower=bracket.lower if bracket is not None else None,
        percentile_upper=bracket.upper if bracket is not None else None,
        z_score=z,
        reference_mean=ref_mean,
        reference_std=ref_std,
        reliable=reliable,
        caveat=caveat,
    )


def _norm_cdf(x: float) -> float:
    """Standard normal CDF using math.erfc (no scipy dependency)."""
    return 0.5 * math.erfc(-x / math.sqrt(2))
