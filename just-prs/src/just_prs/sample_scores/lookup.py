"""High-level precomputed PRS lookup. Low-level engines stay network-free."""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl
from eliot import log_message, start_action

from just_prs.models import PRSResult
from just_prs.sample_scores.fingerprints import local_strand_flips_path, scoring_file_fingerprint
from just_prs.sample_scores.identity import resolve_sample
from just_prs.sample_scores.models import (
    DEFAULT_SAMPLE_SCORES_REPO,
    SCORE_ALGORITHM_VERSION,
    ComputationSource,
    PrecomputedPolicy,
    ScoreProfile,
    match_score_profile,
)
from just_prs.sample_scores.store import (
    ensure_local_dataset,
    has_current_runtime_row,
    load_samples,
    lookup_runtime_row,
)
from just_prs.scoring import (
    ensure_scoring_file,
    parquet_cache_is_readable,
    resolve_cache_dir,
    scoring_parquet_path,
)


class PrecomputedMiss(Exception):
    """Raised when ``PrecomputedPolicy.REQUIRE`` cannot return a published result."""


def _restoration_enabled(reference_restoration: object) -> bool:
    """WGS restoration only. A Chip scope has no published profile yet."""
    return reference_restoration is True


def _scoring_fingerprint(
    pgs_id: str,
    genome_build: str,
    scores_cache: Path,
    cache_dir: Path,
    *,
    fetch: bool,
) -> str | None:
    """The scoring fingerprint the engine would publish, strand flips included (#16).

    The flip table is the one in ``<cache>/reference/`` (``PRSCatalog`` and
    ``prs compute`` pull it before looking up); without it a listed score's
    digest differs from the published one and the lookup misses.

    A score's file can change after its results are published, so without the file nothing
    says the result is still right. ``fetch`` gets it as computing the score would; None
    when it cannot be had.
    """
    from just_prs.strand import flips_for_score

    path = scoring_parquet_path(pgs_id, scores_cache, genome_build)
    if not parquet_cache_is_readable(path):
        if not fetch:
            return None
        try:
            path = ensure_scoring_file(pgs_id, scores_cache, genome_build, mirror=True)
        except Exception as exc:
            log_message(message_type="sample_scores:scoring_file_unavailable", pgs_id=pgs_id, error=str(exc))
            return None
        if not parquet_cache_is_readable(path):
            return None
    flips = local_strand_flips_path(cache_dir, genome_build)
    return scoring_file_fingerprint(path, flips_for_score(flips, pgs_id))


#: Karyotype per genotype content (``genotype_sha256_v1``) and build: many scores, one genome.
_KARYOTYPES: dict[tuple[str, str], str] = {}


def _published_karyotype(genotype_sha256: str, genotypes: pl.LazyFrame | None, source: Path | None, build: str) -> str:
    """The karyotype the sample was scored with. The table does not carry it, and the
    per-sex curve and a prevalence for one sex (#22) both need it."""
    from just_prs.karyotype import resolve_karyotype

    key = (genotype_sha256, build)
    if key not in _KARYOTYPES:
        call = resolve_karyotype(
            None, genotypes_lf=genotypes, genotypes_parquet=source if genotypes is None else None, genome_build=build,
        )
        _KARYOTYPES[key] = call.karyotype.value
    return _KARYOTYPES[key]


def lookup_precomputed_prs(
    *,
    pgs_id: str,
    genome_build: str = "GRCh38",
    vcf_path: Path | str | None = None,
    genotypes_lf: pl.LazyFrame | None = None,
    genotypes_parquet: str | Path | None = None,
    alias: str | None = None,
    reference_restoration: object = False,
    genotype_input_mode: str = "auto",
    maf_fill: bool = False,
    cache_dir: Path | None = None,
    scores_cache: Path | None = None,
    repo_id: str = DEFAULT_SAMPLE_SCORES_REPO,
    pull: bool = True,
) -> PRSResult | None:
    """Return a published ``PRSResult`` when identity, profile, and provenance match.

    Returns None on any miss (unknown genome, profile mismatch, fingerprint
    mismatch, a row of another ``SCORE_ALGORITHM_VERSION``, missing local/HF dataset). A result is
    returned only when the score's own file was checked against it: with ``pull`` a file not in the
    cache is downloaded first, without it the lookup misses. Never writes an unknown genome.
    """
    root = cache_dir if cache_dir is not None else resolve_cache_dir()
    repo_id = os.environ.get("PRS_SAMPLE_SCORES_REPO") or repo_id
    profile: ScoreProfile | None = match_score_profile(
        genome_build=genome_build,
        reference_restoration=_restoration_enabled(reference_restoration),
        genotype_input_mode=genotype_input_mode,
        maf_fill=maf_fill,
    )
    if profile is None:
        return None

    with start_action(
        action_type="sample_scores:lookup",
        pgs_id=pgs_id,
        score_profile_id=profile.score_profile_id,
        alias=alias,
    ):
        try:
            ensure_local_dataset(root, repo_id=repo_id, pull=pull)
        except Exception as exc:
            log_message(
                message_type="sample_scores:dataset_unavailable",
                error=str(exc),
            )
            return None

        samples = load_samples(root)
        if not samples:
            return None
        # Before the genome is hashed, which reads every row of it: with no row of this score by
        # today's engine, whose genome it is cannot matter.
        if not has_current_runtime_row(
            pgs_id=pgs_id, scoring_build=genome_build, score_profile_id=profile.score_profile_id, cache_dir=root,
        ):
            return None

        source = Path(vcf_path) if vcf_path else None
        if source is not None and source.suffix == ".parquet":
            source = None
        # A caller's frame is what gets scored, so it, not the file beside it, says whose genome it is.
        genotypes: pl.LazyFrame | None = genotypes_lf
        genotypes_path: Path | None = None
        if genotypes is None and genotypes_parquet:
            parquet = Path(genotypes_parquet)
            if parquet_cache_is_readable(parquet):
                genotypes = pl.scan_parquet(parquet)
                genotypes_path = parquet
        elif genotypes is None and source is None and vcf_path and str(vcf_path).endswith(".parquet"):
            parquet = Path(vcf_path)
            if parquet_cache_is_readable(parquet):
                genotypes = pl.scan_parquet(parquet)
                genotypes_path = parquet

        sample = resolve_sample(
            samples,
            source_path=source if source is not None and source.exists() else None,
            genotypes=genotypes,
            genotypes_path=genotypes_path,
            alias=alias,
            cache_dir=root,
        )
        if sample is None or not sample.publication_allowed:
            return None

        from just_prs.canary_audit import catalog_flags_path, excluded_pgs_ids

        flags_path = catalog_flags_path(root)
        if parquet_cache_is_readable(flags_path):
            excluded = set(excluded_pgs_ids(pl.read_parquet(flags_path)))
            if pgs_id.upper() in excluded:
                return None

        row = lookup_runtime_row(
            sample_id=sample.sample_id,
            pgs_id=pgs_id,
            scoring_build=genome_build,
            score_profile_id=profile.score_profile_id,
            cache_dir=root,
        )
        if row is None:
            return None
        if row.sample_genotype_sha256 != sample.genotype_sha256_v1:
            return None
        if row.score_algorithm_version != SCORE_ALGORITHM_VERSION:
            return None
        # Last, since it may download the scoring file.
        fingerprint = _scoring_fingerprint(
            pgs_id,
            genome_build,
            scores_cache if scores_cache is not None else root / "scores",
            root,
            fetch=pull,
        )
        if fingerprint is None or row.scoring_fingerprint != fingerprint:
            return None
        result = row.to_prs_result(repo_id=repo_id)
        readable_source = source if source is not None and source.exists() else None
        if genotypes is not None or readable_source is not None:
            result.karyotype = _published_karyotype(
                sample.genotype_sha256_v1, genotypes, readable_source, genome_build,
            )
        return result


def resolve_official_prs(
    *,
    policy: PrecomputedPolicy | str,
    pgs_id: str,
    compute,
    genome_build: str = "GRCh38",
    vcf_path: Path | str | None = None,
    genotypes_lf: pl.LazyFrame | None = None,
    genotypes_parquet: str | Path | None = None,
    alias: str | None = None,
    reference_restoration: object = False,
    genotype_input_mode: str = "auto",
    maf_fill: bool = False,
    cache_dir: Path | None = None,
    scores_cache: Path | None = None,
    repo_id: str = DEFAULT_SAMPLE_SCORES_REPO,
) -> PRSResult:
    """Lookup under ``policy``, otherwise call ``compute()`` and mark the source."""
    resolved = PrecomputedPolicy(policy)
    if resolved is not PrecomputedPolicy.OFF:
        hit = lookup_precomputed_prs(
            pgs_id=pgs_id,
            genome_build=genome_build,
            vcf_path=vcf_path,
            genotypes_lf=genotypes_lf,
            genotypes_parquet=genotypes_parquet,
            alias=alias,
            reference_restoration=reference_restoration,
            genotype_input_mode=genotype_input_mode,
            maf_fill=maf_fill,
            cache_dir=cache_dir,
            scores_cache=scores_cache,
            repo_id=repo_id,
            pull=resolved is not PrecomputedPolicy.OFF,
        )
        if hit is not None:
            return hit
        if resolved is PrecomputedPolicy.REQUIRE:
            raise PrecomputedMiss(
                f"No published PRS for {pgs_id} under the requested sample/profile"
            )
    result = compute()
    if result.computation_source is None:
        result.computation_source = ComputationSource.COMPUTED.value
    return result
