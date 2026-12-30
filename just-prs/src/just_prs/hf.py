"""HuggingFace Hub integration for pushing/pulling cleaned PGS metadata parquets."""

import json
import os
from collections.abc import Callable
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import huggingface_hub.constants as _hf_constants
import polars as pl
from dotenv import load_dotenv
from eliot import log_message, start_action
from huggingface_hub import HfApi, hf_hub_download

from just_prs.scoring import parquet_cache_is_readable

DEFAULT_HF_PERCENTILES_REPO = "just-dna-seq/prs-percentiles"
DEFAULT_HF_CATALOG_REPO = "just-dna-seq/pgs-catalog"
DEFAULT_HF_SAMPLE_SCORES_REPO = "just-dna-seq/prs-sample-scores"
HF_DATA_PREFIX = "data"

SAMPLE_SCORES_FILES = (
    "samples.parquet",
    "runtime_results.parquet",
    "runtime_manifest.json",
    "sample_ancestry.parquet",
    "evidence_manifest.json",
    "manifest.json",
    "model_analysis.parquet",
    "trait_summaries.parquet",
    "traits.parquet",
    "score_trait_links.parquet",
    "papers.parquet",
    "score_paper_links.parquet",
    "guidelines.parquet",
    "guideline_trait_links.parquet",
    "actionability.parquet",
    "trait_contexts.parquet",
    "record_search_terms.parquet",
)
SAMPLE_SCORES_DOC_FILES = (
    "README.md",
    "AGENTS.md",
    "ANALYSIS.md",
)
INTEGRATION_SAMPLE_SCORES_FILES = (
    "model_analysis.parquet",
    "trait_summaries.parquet",
    "manifest.json",
)
INTEGRATION_SAMPLE_SCORES_DOC_FILES = (
    "README.md",
    "AGENTS.md",
    "ANALYSIS.md",
)
EVIDENCE_SAMPLE_SCORES_FILES = (
    "evidence_manifest.json",
    "traits.parquet",
    "score_trait_links.parquet",
    "papers.parquet",
    "score_paper_links.parquet",
    "guidelines.parquet",
    "guideline_trait_links.parquet",
    "actionability.parquet",
    "trait_contexts.parquet",
    "record_search_terms.parquet",
)
RUNTIME_SAMPLE_SCORES_FILES = (
    "samples.parquet",
    "runtime_results.parquet",
    "runtime_manifest.json",
    "sample_ancestry.parquet",
)
FORBIDDEN_SAMPLE_SCORE_UPLOAD_NAMES = frozenset({
    "identity_cache.json",
    "README.md",
    "AGENTS.md",
    "ANALYSIS.md",
})
FORBIDDEN_SAMPLE_SCORE_UPLOAD_PARTS = frozenset({
    "parts",
    "worker",
    "normalized",
    "evidence_cache",
})

CLEANED_PARQUET_FILES = [
    "scores.parquet",
    "performance.parquet",
    "best_performance.parquet",
    "publications.parquet",
    "score_development_ancestry.parquet",
    "pgs_quality_scores.parquet",
]

REFERENCE_DISTRIBUTIONS_FILE = "reference_distributions.parquet"  # legacy fallback

HF_UPLOAD_TIMEOUT_SEC = 1800
HF_UPLOAD_MAX_RETRIES = 5
HF_UPLOAD_RETRY_DELAY_SEC = 30
HF_DOWNLOAD_TIMEOUT_SEC = 120
HF_DOWNLOAD_MAX_RETRIES = 4
HF_DOWNLOAD_BACKOFF_BASE = 2.0


def _configure_hf_timeouts(timeout_sec: int = HF_UPLOAD_TIMEOUT_SEC) -> None:
    """Raise HuggingFace Hub HTTP timeouts from the 10s default.

    The default 10-second timeout is far too low for large uploads
    (thousands of scoring parquets).  This must be called before any
    HfApi method that performs HTTP requests.
    """
    _hf_constants.DEFAULT_DOWNLOAD_TIMEOUT = timeout_sec
    _hf_constants.DEFAULT_REQUEST_TIMEOUT = timeout_sec
    _hf_constants.DEFAULT_ETAG_TIMEOUT = timeout_sec
    _hf_constants.HF_HUB_DOWNLOAD_TIMEOUT = timeout_sec
    _hf_constants.HF_HUB_ETAG_TIMEOUT = timeout_sec


def distributions_filename(panel: str = "1000g") -> str:
    """Return the panel-aware filename for a reference distributions parquet."""
    return f"{panel}_distributions.parquet"


def distributions_by_sex_filename(panel: str = "1000g") -> str:
    """Filename of the per-sex, per-X-coding curves published beside the legacy file."""
    return f"{panel}_distributions_by_sex.parquet"


def _hf_download_with_retry(
    repo_id: str,
    filename: str,
    repo_type: str = "dataset",
    local_dir: Path | None = None,
    token: str | None = None,
    revision: str | None = None,
) -> str:
    """``hf_hub_download`` with retry on 429 / transient errors."""
    import logging

    from huggingface_hub.errors import LocalEntryNotFoundError
    from huggingface_hub.utils import HfHubHTTPError

    _configure_hf_timeouts(HF_DOWNLOAD_TIMEOUT_SEC)
    _logger = logging.getLogger(__name__)
    last_exc: Exception | None = None
    for attempt in range(HF_DOWNLOAD_MAX_RETRIES):
        try:
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                local_dir=local_dir,
                token=token,
                revision=revision,
            )
        except LocalEntryNotFoundError as exc:
            # The Hub is unreachable and no local copy exists. hf_hub_download already
            # retried the connection, so retrying here only adds minutes offline. It is
            # raised as HfUnreachableError, not as the EntryNotFoundError it subclasses:
            # "unreachable" must never read as "not published" to a caller that skips a
            # missing file (a curves pull would keep the curves and drop a sidecar).
            raise HfUnreachableError(f"HF download {repo_id}/{filename}: the Hub is unreachable") from exc
        except HfHubHTTPError as exc:
            last_exc = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status not in (429, 500, 502, 503, 504):
                raise
            if attempt < HF_DOWNLOAD_MAX_RETRIES - 1:
                delay = HF_DOWNLOAD_BACKOFF_BASE ** attempt
                _logger.warning(
                    "HF download %s/%s failed (%s), retry %d in %.0fs",
                    repo_id, filename, status, attempt + 1, delay,
                )
                time.sleep(delay)
        except (OSError, TimeoutError) as exc:
            last_exc = exc
            if attempt < HF_DOWNLOAD_MAX_RETRIES - 1:
                delay = HF_DOWNLOAD_BACKOFF_BASE ** attempt
                _logger.warning(
                    "HF download %s/%s failed (%s), retry %d in %.0fs",
                    repo_id, filename, exc, attempt + 1, delay,
                )
                time.sleep(delay)
    raise RuntimeError(
        f"HF download {repo_id}/{filename} failed after {HF_DOWNLOAD_MAX_RETRIES} attempts: {last_exc}"
    )


class HfUnreachableError(RuntimeError):
    """The Hub could not be reached and no local copy exists (offline): not "not published"."""


def _resolve_token(token: str | None = None) -> str | None:
    """Resolve HF token: explicit arg > env var (with dotenv loaded)."""
    if token:
        return token
    load_dotenv()
    return os.environ.get("HF_TOKEN")


def _artifact_is_readable(path: Path) -> bool:
    """Validate a downloaded artifact before it is published under its final name."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    if path.suffix == ".parquet":
        return parquet_cache_is_readable(path)
    if path.suffix == ".json":
        try:
            json.loads(path.read_text())
            return True
        except (ValueError, OSError):
            return False
    return True


def _prune_empty_parents(start: Path, stop: Path) -> None:
    """Remove empty directories from ``start`` upward, stopping below ``stop``."""
    current = start
    while current != stop and stop in current.parents:
        try:
            current.rmdir()
        except OSError:
            return  # not empty, or gone already
        current = current.parent


def _pull_flat(
    repo_id: str,
    hf_path: str,
    local_dir: Path,
    token: str | None,
    target_name: str | None = None,
    revision: str | None = None,
) -> Path:
    """Download an HF file and land it **flat** in ``local_dir``. Zero copies.

    ``hf_hub_download`` replicates the repo's directory structure under
    ``local_dir`` and offers no flat option (``subfolder`` is merged into
    ``filename`` before resolution).  The rest of this codebase expects the flat
    name, so the file must be relocated.  Doing that with ``shutil.copy2`` — as
    this module used to — leaves the nested original behind and **doubles every
    artifact on disk** on every pull.

    ``os.replace`` is used instead: both paths live under ``local_dir``, so the
    rename is always same-filesystem (no ``EXDEV``, no copy fallback needed) and
    allocates no data blocks, so unlike a copy it cannot truncate on a full disk.

    HF's own ``local_dir`` cache-hit requires the nested file to be present, so
    moving it means a later pull re-downloads.  That costs nothing here: every
    caller is gated on the flat file first (see :func:`needs_pull`) and never
    reaches HF when the artifact is already good.

    The artifact is validated **before** being published under its final name,
    so a corrupt download can never occupy the path the rest of the system
    trusts.  On failure the nested file is removed so HF re-fetches rather than
    serving a bad cache hit.  A download that raises (a file not on the Hub, a
    dropped connection) also prunes the empty nested folders HF made for it.

    Raises:
        RuntimeError: if the downloaded artifact fails validation.
    """
    try:
        downloaded = Path(
            _hf_download_with_retry(
                repo_id=repo_id,
                filename=hf_path,
                repo_type="dataset",
                local_dir=local_dir,
                token=token,
                revision=revision,
            )
        )
    except Exception:
        # hf_hub_download makes the nested parent before it asks the Hub, so a
        # missing file or a dropped connection leaves an empty data/... behind.
        _prune_empty_parents((local_dir / hf_path).parent, local_dir)
        raise
    target = local_dir / (target_name or Path(hf_path).name)
    if downloaded == target:
        return target

    if not _artifact_is_readable(downloaded):
        downloaded.unlink(missing_ok=True)
        _prune_empty_parents(downloaded.parent, local_dir)
        raise RuntimeError(
            f"HF artifact {repo_id}/{hf_path} failed validation after download; "
            "refusing to publish it to the cache"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(downloaded, target)
    _prune_empty_parents(downloaded.parent, local_dir)
    return target


def needs_pull(path: Path) -> bool:
    """Whether an HF-backed artifact must be (re-)fetched.

    Existence alone is not enough: a file that exists but cannot be parsed is
    never re-pulled by an ``if not path.exists()`` gate, so it poisons the cache
    permanently and every read fails.  An unreadable artifact is unlinked here so
    the next pull repairs it (robustness guarantee 8).
    """
    if not path.exists():
        return True
    if _artifact_is_readable(path):
        return False
    log_message(message_type="hf:cached_artifact_unreadable", path=str(path))
    path.unlink(missing_ok=True)
    return True


def pull_reference_distributions(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
    panel: str = "1000g",
) -> Path | None:
    """Download a panel-aware distributions parquet from the prs-percentiles HF dataset repo.

    Tries the panel-aware filename first (e.g. ``1000g_distributions.parquet``),
    then falls back to the legacy ``reference_distributions.parquet`` for
    backward compatibility.

    Args:
        local_dir: Directory to save the downloaded parquet file.
        repo_id: HuggingFace dataset repository ID for percentiles.
        token: HF API token. If None, loaded from .env / HF_TOKEN env var.
        panel: Reference panel identifier (e.g. ``1000g``, ``hgdp_1kg``).

    Returns:
        Path to the downloaded file, or None if not available in the repo yet.
    """
    import logging

    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    panel_file = distributions_filename(panel)

    with start_action(action_type="hf:pull_reference_distributions", repo_id=repo_id, panel=panel):
        local_dir.mkdir(parents=True, exist_ok=True)

        for candidate in [panel_file, REFERENCE_DISTRIBUTIONS_FILE]:
            try:
                target = _pull_flat(
                    repo_id=repo_id,
                    hf_path=f"{HF_DATA_PREFIX}/{candidate}",
                    local_dir=local_dir,
                    token=resolved_token,
                    target_name=panel_file,
                )
            except (EntryNotFoundError, RepositoryNotFoundError):
                continue

            for sidecar in [
                f"{panel}_quality.parquet",
                f"{panel}_distribution_quality_issues.parquet",
                f"{panel}_distribution_audit_summary.json",
                distributions_by_sex_filename(panel),
            ]:
                try:
                    _pull_flat(
                        repo_id=repo_id,
                        hf_path=f"{HF_DATA_PREFIX}/{sidecar}",
                        local_dir=local_dir,
                        token=resolved_token,
                    )
                except EntryNotFoundError:
                    continue
            return target

        logging.getLogger(__name__).debug(
            "Reference distributions not found on HF (%s) for panel %s", repo_id, panel,
        )
        return None


def pull_reference_distributions_by_sex(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
    panel: str = "1000g",
) -> Path | None:
    """Download ``{panel}_distributions_by_sex.parquet``, or None if it is not published yet."""
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    with start_action(action_type="hf:pull_reference_distributions_by_sex", repo_id=repo_id, panel=panel):
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            return _pull_flat(
                repo_id=repo_id,
                hf_path=f"{HF_DATA_PREFIX}/{distributions_by_sex_filename(panel)}",
                local_dir=local_dir,
                token=_resolve_token(token),
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None


def reference_publication_files(
    parquet_path: Path,
    panel: str,
    quality_report_path: Path | None = None,
    issue_report_path: Path | None = None,
    audit_summary_path: Path | None = None,
    by_sex_path: Path | None = None,
    matched_rows_index: pl.DataFrame | None = None,
    generator: tuple[str | None, str | None] | None = None,
) -> dict[str, Path | bytes]:
    """What the curves' one commit to prs-percentiles holds, by path in the repo.

    The curves and every sidecar that exists, and with a matched-row index (#17) the
    index itself and the dataset card. The manifests are not in it: they are uploaded
    before it (``push_matched_rows``), so the index never names a file that is absent.
    """
    import io

    from just_prs.reference import generator_identity
    from just_prs.reference_publish import (
        matched_rows_index_filename,
        published_matched_rows_index,
        reference_percentiles_card,
    )

    files: dict[str, Path | bytes] = {f"{HF_DATA_PREFIX}/{distributions_filename(panel)}": parquet_path}
    sidecars = {
        f"{panel}_quality.parquet": quality_report_path,
        f"{panel}_distribution_quality_issues.parquet": issue_report_path,
        f"{panel}_distribution_audit_summary.json": audit_summary_path,
        distributions_by_sex_filename(panel): by_sex_path,
    }
    for name, path in sidecars.items():
        if path is not None and path.exists():
            files[f"{HF_DATA_PREFIX}/{name}"] = path
    if matched_rows_index is not None:
        buffer = io.BytesIO()
        published_matched_rows_index(matched_rows_index).write_parquet(buffer)
        files[f"{HF_DATA_PREFIX}/{matched_rows_index_filename(panel)}"] = buffer.getvalue()
        card = reference_percentiles_card(panel, matched_rows_index, generator or generator_identity())
        files["README.md"] = card.encode()
    return files


def _remote_lfs_sha256(api: HfApi, repo_id: str, folder: str) -> dict[str, str]:
    """``path_in_repo -> sha256`` of the LFS files under ``folder`` (empty when it does not exist)."""
    from huggingface_hub.errors import EntryNotFoundError

    try:
        entries = list(api.list_repo_tree(repo_id, path_in_repo=folder, repo_type="dataset", recursive=True))
    except EntryNotFoundError:
        return {}
    found: dict[str, str] = {}
    for entry in entries:
        lfs = getattr(entry, "lfs", None)
        if lfs is not None:
            found[entry.path] = lfs.sha256
    return found


def push_matched_rows(
    index: pl.DataFrame,
    panel: str,
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
    batch_size: int = 500,
    log: Callable[[str], None] | None = None,
) -> str | None:
    """Upload the matched-row manifests of ``index`` (``collect_matched_rows``) that HF lacks.

    A manifest already published with the same SHA-256 (the LFS object id) is skipped,
    so an interrupted upload resumes where it stopped. Each batch is one commit on the
    head the previous one made. Returns the head after the last commit, or the head as
    found when nothing was missing; None without a token.
    """
    from huggingface_hub import CommitOperationAdd

    resolved_token = _resolve_token(token)
    if not resolved_token:
        return None
    with start_action(action_type="hf:push_matched_rows", repo_id=repo_id, panel=panel, n=index.height):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        head = api.repo_info(repo_id=repo_id, repo_type="dataset").sha
        remote = _remote_lfs_sha256(api, repo_id, f"{HF_DATA_PREFIX}/matched_rows/{panel}")
        published = pl.DataFrame(
            {"path_in_repo": list(remote), "sha256": list(remote.values())},
            schema={"path_in_repo": pl.Utf8, "sha256": pl.Utf8},
        )
        todo = index.join(published, on=["path_in_repo", "sha256"], how="anti")
        if log is not None:
            log(f"Matched-row manifests {panel}: {index.height - todo.height} already on HF, {todo.height} to upload")
        for start in range(0, todo.height, batch_size):
            batch = todo.slice(start, batch_size)
            info = api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=[
                    CommitOperationAdd(path_in_repo=row["path_in_repo"], path_or_fileobj=row["local_path"])
                    for row in batch.iter_rows(named=True)
                ],
                commit_message=f"Matched-row manifests {panel}: {start + batch.height}/{todo.height}",
                parent_commit=head,
            )
            head = info.oid
            if log is not None:
                log(
                    f"Matched-row manifests {panel}: {start + batch.height}/{todo.height} uploaded "
                    f"({int(batch['bytes'].sum()) / 1e9:.2f} GB this batch)"
                )
        return head


def push_reference_distributions(
    parquet_path: Path,
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
    panel: str = "1000g",
    quality_report_path: Path | None = None,
    issue_report_path: Path | None = None,
    audit_summary_path: Path | None = None,
    by_sex_path: Path | None = None,
    matched_rows_index: pl.DataFrame | None = None,
    parent_commit: str | None = None,
    log: Callable[[str], None] | None = None,
) -> str | None:
    """Publish the reference curves to prs-percentiles in one commit, and return it.

    With ``matched_rows_index`` (#17) the manifests it lists are uploaded first
    (``push_matched_rows``), then one commit holds the curves, every sidecar, the
    index and the dataset card, its message naming ``REFERENCE_SCORES_VERSION`` and
    the manifest version. ``parent_commit`` (the head the caller read) makes the
    publish fail rather than overwrite a commit made since. None without a token.
    """
    from huggingface_hub import CommitOperationAdd

    from just_prs.reference import generator_identity
    from just_prs.reference_publish import reference_commit_message

    resolved_token = _resolve_token(token)
    if not resolved_token:
        return None
    with start_action(action_type="hf:push_reference_distributions", repo_id=repo_id, panel=panel):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        head = api.repo_info(repo_id=repo_id, repo_type="dataset").sha
        if parent_commit is not None and parent_commit != head:
            raise RuntimeError(f"{repo_id} moved: head {head}, expected {parent_commit}; nothing was published")
        generator = generator_identity()
        if matched_rows_index is not None:
            head = push_matched_rows(matched_rows_index, panel, repo_id=repo_id, token=resolved_token, log=log)
            message = reference_commit_message(panel, matched_rows_index, generator)
        else:
            message = f"Reference curves {panel}"
        files = reference_publication_files(
            parquet_path, panel, quality_report_path, issue_report_path, audit_summary_path, by_sex_path,
            matched_rows_index, generator,
        )
        info = api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=[
                CommitOperationAdd(path_in_repo=path, path_or_fileobj=source if isinstance(source, bytes) else str(source))
                for path, source in files.items()
            ],
            commit_message=message,
            parent_commit=head,
        )
        return info.oid


def pull_matched_rows(
    pgs_id: str,
    local_dir: Path,
    panel: str = "1000g",
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
) -> Path | None:
    """Download one score's published matched-row manifest, or None if it is not published.

    Never pulled with the curves: the manifests run to tens of gigabytes, and a reader
    wants the one score it checks.
    """
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    from just_prs.reference_publish import matched_rows_repo_path

    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _pull_flat(
            repo_id=repo_id,
            hf_path=matched_rows_repo_path(panel, pgs_id.upper()),
            local_dir=local_dir,
            token=_resolve_token(token),
            target_name=f"{pgs_id.upper()}_matched_rows.parquet",
        )
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None


def push_reference_distributions_by_sex(
    parquet_path: Path,
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
    panel: str = "1000g",
) -> None:
    """Upload only ``data/{panel}_distributions_by_sex.parquet``, leaving the legacy curves as published."""
    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:push_reference_distributions_by_sex", repo_id=repo_id, panel=panel):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.upload_file(
            path_or_fileobj=str(parquet_path),
            path_in_repo=f"{HF_DATA_PREFIX}/{distributions_by_sex_filename(panel)}",
            repo_id=repo_id,
            repo_type="dataset",
        )


REFERENCE_ALLELE_UNIVERSE_FILE = "reference_allele_universe.parquet"
HF_REFERENCE_PREFIX = "data/reference"
HF_ANCESTRY_PREFIX = "data/ancestry"


def ancestry_model_basenames(panel: str, build: str) -> list[str]:
    """The 3 artifact basenames for a (panel, build) ancestry model.

    Mirrors ``just_prs.ancestry_adapter.panel_paths`` naming (kept in sync here to avoid a
    circular import). sites parquet, reference-PC parquet, and the meta JSON.
    """
    stem = f"ancestry_model_{panel}_{build}"
    return [f"{stem}.parquet", f"ancestry_refpcs_{panel}_{build}.parquet", f"{stem}_meta.json"]


def push_ancestry_model(
    model_dir: Path,
    panel: str,
    build: str,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> None:
    """Upload a (panel, build) ancestry-PCA model to ``data/ancestry/`` on the HF repo.

    Published to the catalog repo, alongside the reference-allele universes
    (``data/reference/``), as build-time-precomputed reference data.

    Uploads the small sites/refpcs parquets + meta JSON built by
    ``just_vcf.ancestry.build_pca_panel`` (the reference genomes never ship).
    """
    resolved_token = _resolve_token(token)
    with start_action(
        action_type="hf:push_ancestry_model", repo_id=repo_id, panel=panel, build=build
    ):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        for name in ancestry_model_basenames(panel, build):
            src = model_dir / name
            if not src.exists():
                raise FileNotFoundError(f"ancestry model artifact missing: {src}")
            api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=f"{HF_ANCESTRY_PREFIX}/{name}",
                repo_id=repo_id,
                repo_type="dataset",
            )


def pull_ancestry_model(
    local_dir: Path,
    panel: str,
    build: str,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> Path | None:
    """Download a (panel, build) ancestry model from ``data/ancestry/``.

    Returns ``local_dir`` if the sites parquet was fetched, else None (not yet hosted).
    """
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    with start_action(
        action_type="hf:pull_ancestry_model", repo_id=repo_id, panel=panel, build=build
    ):
        local_dir.mkdir(parents=True, exist_ok=True)
        got_sites = False
        for name in ancestry_model_basenames(panel, build):
            try:
                _pull_flat(
                    repo_id=repo_id,
                    hf_path=f"{HF_ANCESTRY_PREFIX}/{name}",
                    local_dir=local_dir,
                    token=resolved_token,
                )
            except (EntryNotFoundError, RepositoryNotFoundError):
                continue
            if name.endswith(".parquet") and "refpcs" not in name:
                got_sites = True
        return local_dir if got_sites else None


def reference_allele_universe_filename(genome_build: str = "GRCh38") -> str:
    """Build-aware filename for the reference-allele universe parquet.

    GRCh38 keeps the unsuffixed historical name so the already-published HF
    artifact and existing local caches keep resolving; every other build gets a
    ``_<build>`` suffix so multiple builds can coexist side by side.
    """
    if genome_build == "GRCh38":
        return REFERENCE_ALLELE_UNIVERSE_FILE
    return f"reference_allele_universe_{genome_build}.parquet"


def push_reference_allele_universe(
    parquet_path: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
    genome_build: str = "GRCh38",
) -> None:
    """Upload the precomputed reference-allele universe to the catalog HF repo.

    Stored as ``data/reference/reference_allele_universe[_<build>].parquet`` — a
    small ``(genome_build, chrom, pos, ref, ref_source)`` table keyed to the
    catalog's scoring positions, consumed at runtime to fill missing reference
    alleles. GRCh38 is unsuffixed (back-compat); other builds are suffixed.
    """
    filename = reference_allele_universe_filename(genome_build)
    resolved_token = _resolve_token(token)
    with start_action(
        action_type="hf:push_reference_allele_universe",
        repo_id=repo_id,
        genome_build=genome_build,
    ):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(parquet_path),
            path_in_repo=f"{HF_REFERENCE_PREFIX}/{filename}",
            repo_id=repo_id,
            repo_type="dataset",
        )


def pull_reference_allele_universe(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
    genome_build: str = "GRCh38",
) -> Path | None:
    """Download the reference-allele universe parquet from the catalog HF repo.

    Returns the local path, or None if the repo does not host it yet.
    """
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    filename = reference_allele_universe_filename(genome_build)
    resolved_token = _resolve_token(token)
    with start_action(
        action_type="hf:pull_reference_allele_universe",
        repo_id=repo_id,
        genome_build=genome_build,
    ):
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            return _pull_flat(
                repo_id=repo_id,
                hf_path=f"{HF_REFERENCE_PREFIX}/{filename}",
                local_dir=local_dir,
                token=resolved_token,
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None


STRAND_FLIPS_FILE = "strand_flips.parquet"


def strand_flips_filename(genome_build: str = "GRCh38") -> str:
    """Build-aware filename of the strand-flip table (#16): GRCh38 unsuffixed, others ``_<build>``."""
    if genome_build == "GRCh38":
        return STRAND_FLIPS_FILE
    return f"strand_flips_{genome_build}.parquet"


def push_strand_flips(
    parquet_path: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
    genome_build: str = "GRCh38",
) -> None:
    """Upload the strand-flip table to the catalog HF repo.

    Stored as ``data/reference/strand_flips[_<build>].parquet``: one row per scoring
    row given on the reverse strand (``pgs_id, chrom, pos, effect_allele,
    other_allele`` → flipped alleles), decided once from the 1000G panel's sites
    (``just_prs.strand``) and applied by every matcher.
    """
    _push_reference_table(parquet_path, strand_flips_filename(genome_build), "strand_flips", repo_id, token)


def _push_reference_table(parquet_path: Path, filename: str, label: str, repo_id: str, token: str | None) -> None:
    resolved_token = _resolve_token(token)
    with start_action(action_type=f"hf:push_{label}", repo_id=repo_id, filename=filename):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(parquet_path),
            path_in_repo=f"{HF_REFERENCE_PREFIX}/{filename}",
            repo_id=repo_id,
            repo_type="dataset",
        )


def pull_strand_flips(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
    genome_build: str = "GRCh38",
) -> Path | None:
    """Download the strand-flip table into ``local_dir`` (``<cache>/reference/``).

    Returns the local path, or None if the repo does not host it yet.
    """
    return _pull_reference_table(local_dir, strand_flips_filename(genome_build), "strand_flips", repo_id, token)


def _pull_reference_table(
    local_dir: Path, filename: str, label: str, repo_id: str, token: str | None
) -> Path | None:
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    with start_action(action_type=f"hf:pull_{label}", repo_id=repo_id, filename=filename):
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            return _pull_flat(
                repo_id=repo_id,
                hf_path=f"{HF_REFERENCE_PREFIX}/{filename}",
                local_dir=local_dir,
                token=resolved_token,
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None


def ensure_strand_flips(
    local_dir: Path,
    genome_build: str = "GRCh38",
    *,
    max_age_hours: float = 24.0,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> Path | None:
    """The local strand-flip table (#16), pulled on a miss and kept current.

    The table grows with the catalog: a host that pulled it once would score every
    later score with no flips. So a readable local copy is checked against the
    published file's last commit at most once per ``max_age_hours`` (``0`` = at every
    call), and pulled again when that commit is newer. The check is stamped in
    ``.<file>.checked_at`` beside it, touched on every check, so an offline host waits
    a full period; the table itself is never touched, so its mtime stays the time it
    was pulled. A failed check or pull keeps the local copy. Returns None only when no
    readable table exists locally.
    """
    return _ensure_reference_table(
        local_dir, strand_flips_filename(genome_build), "strand_flips", max_age_hours, repo_id, token,
        pull=lambda: pull_strand_flips(local_dir, repo_id=repo_id, token=token, genome_build=genome_build),
    )


def _ensure_reference_table(
    local_dir: Path, filename: str, label: str, max_age_hours: float, repo_id: str, token: str | None,
    *, pull: Callable[[], Path | None],
) -> Path | None:
    path = local_dir / filename
    if needs_pull(path):
        try:
            pull()
        except Exception as exc:  # offline / not published: scored without it
            log_message(message_type=f"hf:{label}_pull_failed", filename=filename, error=str(exc))
        return None if needs_pull(path) else path

    stamp = local_dir / f".{filename}.checked_at"
    if max_age_hours > 0 and stamp.exists() and time.time() - stamp.stat().st_mtime < max_age_hours * 3600:
        return path
    stamp.touch()
    try:
        published = published_file_time(f"{HF_REFERENCE_PREFIX}/{filename}", repo_id, token)
        if published is not None and published > path.stat().st_mtime:
            pull()
            log_message(message_type=f"hf:{label}_refreshed", filename=filename, published=published)
    except Exception as exc:  # keep the local copy
        log_message(message_type=f"hf:{label}_check_failed", filename=filename, error=str(exc))
    return path


def push_panel_rows(
    parquet_path: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
    genome_build: str = "GRCh38",
) -> None:
    """Upload the per-row panel table (``just_prs.panel_rows``, #24) beside the reference-allele universe."""
    from just_prs.panel_rows import panel_rows_filename

    _push_reference_table(parquet_path, panel_rows_filename(genome_build), "panel_rows", repo_id, token)


def ensure_panel_rows(
    local_dir: Path,
    genome_build: str = "GRCh38",
    *,
    max_age_hours: float = 24.0,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> Path | None:
    """The local per-row panel table (#24), pulled and kept current as ``ensure_strand_flips`` does."""
    from just_prs.panel_rows import panel_rows_filename

    filename = panel_rows_filename(genome_build)
    return _ensure_reference_table(
        local_dir, filename, "panel_rows", max_age_hours, repo_id, token,
        pull=lambda: _pull_reference_table(local_dir, filename, "panel_rows", repo_id, token),
    )


HF_METADATA_PREFIX = "data/metadata"
CURATION_FILES = (
    "score_annotations.parquet",
    "trait_clusters.parquet",
    "concept_search_terms.parquet",
    "curation_review.parquet",
    "curation_manifest.json",
)


def push_curation_tables(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
    commit_message: str = "Update curated score annotations and trait clusters",
) -> list[str]:
    """Upload the compiled curation tables to ``data/metadata/`` in one commit.

    All files in ``CURATION_FILES`` go in a single ``create_commit`` so a
    reader never sees annotations from one build next to clusters from another.
    Returns the uploaded names; raises when a file is missing or no token is set.
    """
    from huggingface_hub import CommitOperationAdd

    resolved_token = _resolve_token(token)
    if not resolved_token:
        raise RuntimeError("HF_TOKEN is not set (explicit arg, .env, or environment); nothing was published.")
    missing = [name for name in CURATION_FILES if not (local_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"curation build output is incomplete in {local_dir}: missing {', '.join(missing)}")
    operations = [
        CommitOperationAdd(path_in_repo=f"{HF_METADATA_PREFIX}/{name}", path_or_fileobj=str(local_dir / name))
        for name in CURATION_FILES
    ]
    with start_action(action_type="hf:push_curation_tables", repo_id=repo_id):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=commit_message,
        )
    return list(CURATION_FILES)


def pull_curation_tables(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> dict[str, Path]:
    """Download the curation tables into ``local_dir`` (flat). Missing files are skipped."""
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    pulled: dict[str, Path] = {}
    with start_action(action_type="hf:pull_curation_tables", repo_id=repo_id):
        local_dir.mkdir(parents=True, exist_ok=True)
        for name in CURATION_FILES:
            try:
                pulled[name] = _pull_flat(
                    repo_id=repo_id,
                    hf_path=f"{HF_METADATA_PREFIX}/{name}",
                    local_dir=local_dir,
                    token=resolved_token,
                )
            except (EntryNotFoundError, RepositoryNotFoundError):
                continue
    return pulled


def push_reference_audit_sidecars(
    *,
    quality_report_path: Path | None = None,
    issue_report_path: Path | None = None,
    audit_summary_path: Path | None = None,
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
    panel: str = "1000g",
) -> None:
    """Upload reference percentile audit sidecars without re-uploading distributions."""
    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:push_reference_audit_sidecars", repo_id=repo_id, panel=panel):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        for path, path_in_repo in [
            (quality_report_path, f"{HF_DATA_PREFIX}/{panel}_quality.parquet"),
            (issue_report_path, f"{HF_DATA_PREFIX}/{panel}_distribution_quality_issues.parquet"),
            (audit_summary_path, f"{HF_DATA_PREFIX}/{panel}_distribution_audit_summary.json"),
        ]:
            if path is None or not path.exists():
                continue
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
            )


def pull_sample_scores(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_SAMPLE_SCORES_REPO,
    token: str | None = None,
    revision: str | None = None,
) -> Path:
    """Download the public sample-score dataset flat into ``local_dir``.

    Missing files are skipped so a partial first publish (samples only) still
    lands. Network or repo errors propagate to the caller.
    """
    import logging

    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    local_dir.mkdir(parents=True, exist_ok=True)
    with start_action(action_type="hf:pull_sample_scores", repo_id=repo_id, revision=revision):
        for name in SAMPLE_SCORES_FILES:
            target = local_dir / name
            if revision is None and not needs_pull(target):
                continue
            try:
                _pull_flat(
                    repo_id=repo_id,
                    hf_path=f"{HF_DATA_PREFIX}/{name}",
                    local_dir=local_dir,
                    token=resolved_token,
                    target_name=name,
                    revision=revision,
                )
            except (EntryNotFoundError, RepositoryNotFoundError):
                logging.getLogger(__name__).debug(
                    "sample-scores file %s not on HF (%s)", name, repo_id,
                )
        for name in SAMPLE_SCORES_DOC_FILES:
            target = local_dir / name
            if revision is None and not needs_pull(target):
                continue
            try:
                _pull_flat(
                    repo_id=repo_id,
                    hf_path=name,
                    local_dir=local_dir,
                    token=resolved_token,
                    target_name=name,
                    revision=revision,
                )
            except (EntryNotFoundError, RepositoryNotFoundError):
                logging.getLogger(__name__).debug(
                    "sample-scores doc %s not on HF (%s)", name, repo_id,
                )
    return local_dir


class SampleScorePublishError(ValueError):
    """Allowlist or parent-revision guard rejected a sample-score publish."""


def assert_sample_score_parent_revision(
    current_sha: str | None,
    parent_commit: str | None,
) -> None:
    """Reject a publish when the remote HEAD moved past the expected parent."""
    if parent_commit is not None and current_sha and parent_commit != current_sha:
        raise SampleScorePublishError(
            f"parent revision changed: expected {parent_commit}, repo is {current_sha}"
        )


def sample_score_commit_operations(
    local_dir: Path,
    names: tuple[str, ...],
    *,
    path_in_repo_prefix: str = HF_DATA_PREFIX,
) -> list[object]:
    """Build ``CommitOperationAdd`` entries for an explicit allowlist.

    Rejects identity cache, checkpoint parts, worker reports, normalized genomes,
    cache directories, and root docs. Missing allowlisted files are skipped.
    """
    from huggingface_hub import CommitOperationAdd

    operations: list[object] = []
    for name in names:
        if name in FORBIDDEN_SAMPLE_SCORE_UPLOAD_NAMES:
            raise SampleScorePublishError(f"refusing to upload forbidden name {name}")
        if Path(name).name != name or "/" in name or "\\" in name:
            raise SampleScorePublishError(f"refusing non-flat upload path {name}")
        path = (local_dir / name).resolve()
        try:
            path.relative_to(local_dir.resolve())
        except ValueError as exc:
            raise SampleScorePublishError(f"upload path escapes local_dir: {path}") from exc
        if any(part in FORBIDDEN_SAMPLE_SCORE_UPLOAD_PARTS for part in path.parts):
            raise SampleScorePublishError(f"refusing cache/local artifact {path}")
        if not path.exists():
            continue
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"{path_in_repo_prefix}/{name}",
                path_or_fileobj=str(path),
            )
        )
    return operations


def _atomic_sample_score_commit(
    local_dir: Path,
    names: tuple[str, ...],
    *,
    repo_id: str,
    token: str | None,
    commit_message: str,
    parent_commit: str | None = None,
) -> list[str]:
    """One ``create_commit`` for the allowlist. No token ⇒ not published."""
    resolved_token = _resolve_token(token)
    if not resolved_token:
        return []
    operations = sample_score_commit_operations(local_dir, names)
    if not operations:
        return []
    _configure_hf_timeouts()
    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    current_sha = getattr(info, "sha", None)
    assert_sample_score_parent_revision(current_sha, parent_commit)
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=commit_message,
        parent_commit=parent_commit or current_sha,
    )
    return [Path(str(op.path_in_repo)).name for op in operations]


def push_sample_score_runtime(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_SAMPLE_SCORES_REPO,
    token: str | None = None,
    parent_commit: str | None = None,
) -> list[str]:
    """Upload only runtime-owned artifacts. Never uploads evidence or docs."""
    with start_action(action_type="hf:push_sample_score_runtime", repo_id=repo_id):
        return _atomic_sample_score_commit(
            local_dir,
            RUNTIME_SAMPLE_SCORES_FILES,
            repo_id=repo_id,
            token=token,
            commit_message="Publish public-sample runtime scores",
            parent_commit=parent_commit,
        )


def push_sample_score_evidence(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_SAMPLE_SCORES_REPO,
    token: str | None = None,
    parent_commit: str | None = None,
) -> list[str]:
    """Upload evidence tables + evidence_manifest.json. Never uploads runtime or root docs."""
    with start_action(action_type="hf:push_sample_score_evidence", repo_id=repo_id):
        return _atomic_sample_score_commit(
            local_dir,
            EVIDENCE_SAMPLE_SCORES_FILES,
            repo_id=repo_id,
            token=token,
            commit_message="Publish catalog evidence tables",
            parent_commit=parent_commit,
        )


def sample_score_integration_commit_operations(local_dir: Path) -> list[object]:
    """Integration-owned paths: three under ``data/`` plus root docs."""
    from huggingface_hub import CommitOperationAdd

    expected = len(INTEGRATION_SAMPLE_SCORES_FILES) + len(INTEGRATION_SAMPLE_SCORES_DOC_FILES)
    operations: list[object] = []
    for name in INTEGRATION_SAMPLE_SCORES_FILES:
        if Path(name).name != name or "/" in name or "\\" in name:
            raise SampleScorePublishError(f"refusing non-flat upload path {name}")
        path = (local_dir / name).resolve()
        try:
            path.relative_to(local_dir.resolve())
        except ValueError as exc:
            raise SampleScorePublishError(f"upload path escapes local_dir: {path}") from exc
        if any(part in FORBIDDEN_SAMPLE_SCORE_UPLOAD_PARTS for part in path.parts):
            raise SampleScorePublishError(f"refusing cache/local artifact {path}")
        if name == "identity_cache.json":
            raise SampleScorePublishError(f"refusing to upload forbidden name {name}")
        if not path.exists():
            raise SampleScorePublishError(f"missing integration file {name}")
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"{HF_DATA_PREFIX}/{name}",
                path_or_fileobj=str(path),
            )
        )
    for name in INTEGRATION_SAMPLE_SCORES_DOC_FILES:
        path = (local_dir / name).resolve()
        try:
            path.relative_to(local_dir.resolve())
        except ValueError as exc:
            raise SampleScorePublishError(f"upload path escapes local_dir: {path}") from exc
        if not path.exists():
            raise SampleScorePublishError(f"missing integration doc {name}")
        operations.append(
            CommitOperationAdd(
                path_in_repo=name,
                path_or_fileobj=str(path),
            )
        )
    if len(operations) != expected:
        raise SampleScorePublishError(
            f"integration commit must have exactly {expected} paths, got {len(operations)}"
        )
    return operations


def push_sample_score_integration(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_SAMPLE_SCORES_REPO,
    token: str | None = None,
    parent_commit: str | None = None,
) -> str | None:
    """Upload analysis tables, final manifest, and root docs in one commit.

    Returns the new commit SHA, or ``None`` when ``HF_TOKEN`` is unset.
    """
    with start_action(action_type="hf:push_sample_score_integration", repo_id=repo_id):
        resolved_token = _resolve_token(token)
        if not resolved_token:
            return None
        operations = sample_score_integration_commit_operations(local_dir)
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        info = api.repo_info(repo_id=repo_id, repo_type="dataset")
        current_sha = getattr(info, "sha", None)
        assert_sample_score_parent_revision(current_sha, parent_commit)
        commit = api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message="Publish public-sample score integration",
            parent_commit=parent_commit or current_sha,
        )
        return str(getattr(commit, "oid", None) or getattr(info, "sha", "") or "")



def push_sample_scores(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_SAMPLE_SCORES_REPO,
    token: str | None = None,
) -> None:
    """Upload any present sample-score files. Prefer the typed push helpers."""
    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:push_sample_scores", repo_id=repo_id):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        for name in SAMPLE_SCORES_FILES:
            path = local_dir / name
            if not path.exists():
                continue
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=f"{HF_DATA_PREFIX}/{name}",
                repo_id=repo_id,
                repo_type="dataset",
            )
        for name in SAMPLE_SCORES_DOC_FILES:
            path = local_dir / name
            if not path.exists():
                continue
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=name,
                repo_id=repo_id,
                repo_type="dataset",
            )


def pull_catalog_scoring_flags(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> Path | None:
    """Download catalog_scoring_flags.parquet from the pgs-catalog HF dataset.

    Args:
        local_dir: Directory to save the downloaded parquet (``<cache>/metadata``).
        repo_id: HuggingFace dataset repository ID for the catalog.
        token: HF API token. If None, loaded from .env / HF_TOKEN env var.
    """
    import logging

    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:pull_catalog_scoring_flags", repo_id=repo_id):
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            return _pull_flat(
                repo_id=repo_id,
                hf_path=f"{HF_DATA_PREFIX}/metadata/catalog_scoring_flags.parquet",
                local_dir=local_dir,
                token=resolved_token,
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            logging.getLogger(__name__).debug(
                "catalog_scoring_flags.parquet not found on HF (%s)", repo_id,
            )
            return None


def push_catalog_scoring_flags(
    parquet_path: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> None:
    """Upload catalog scoring flags to ``data/metadata/catalog_scoring_flags.parquet``."""
    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:push_catalog_scoring_flags", repo_id=repo_id):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(parquet_path),
            path_in_repo=f"{HF_DATA_PREFIX}/metadata/catalog_scoring_flags.parquet",
            repo_id=repo_id,
            repo_type="dataset",
        )


def pull_scoring_parquet(
    pgs_id: str,
    scores_dir: Path,
    genome_build: str = "GRCh38",
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> Path | None:
    """Download one scoring parquet from the catalog mirror (``data/scores/``).

    The mirror holds the same spec-parsed parquet ``ensure_scoring_file`` would
    write, so pulling it skips the eager ``.txt.gz`` parse, which for a
    multi-million-variant score costs several GB of RAM.

    Returns:
        Path to ``<scores_dir>/<pgs_id>_hmPOS_<build>.parquet``, or None when the
        mirror has no file for this ID/build.
    """
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:pull_scoring_parquet", pgs_id=pgs_id, genome_build=genome_build):
        scores_dir.mkdir(parents=True, exist_ok=True)
        try:
            return _pull_flat(
                repo_id=repo_id,
                hf_path=f"{HF_DATA_PREFIX}/scores/{pgs_id}_hmPOS_{genome_build}.parquet",
                local_dir=scores_dir,
                token=resolved_token,
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            log_message(message_type="hf:scoring_parquet_not_mirrored", pgs_id=pgs_id, genome_build=genome_build)
            return None


def pull_chip_coverage(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
) -> Path | None:
    """Download chip_coverage.parquet from the prs-percentiles HF dataset repo.

    Args:
        local_dir: Directory to save the downloaded parquet file.
        repo_id: HuggingFace dataset repository ID for percentiles.
        token: HF API token. If None, loaded from .env / HF_TOKEN env var.

    Returns:
        Path to the downloaded file, or None if not available in the repo yet.
    """
    import logging

    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:pull_chip_coverage", repo_id=repo_id):
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            return _pull_flat(
                repo_id=repo_id,
                hf_path=f"{HF_DATA_PREFIX}/chip_coverage.parquet",
                local_dir=local_dir,
                token=resolved_token,
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            logging.getLogger(__name__).debug(
                "chip_coverage.parquet not found on HF (%s)", repo_id,
            )
            return None


def push_chip_coverage(
    parquet_path: Path,
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
) -> None:
    """Upload a consumer-chip coverage parquet to the prs-percentiles HF dataset repo.

    The file is uploaded as ``data/chip_coverage.parquet``. It reports, per PGS ID
    and per consumer genotyping chip, how many of the score's variants are directly
    typed (vs requiring imputation). End users pull this to label each PRS
    "array-ready" or "imputation-required" for a given chip.

    Args:
        parquet_path: Local path to the chip coverage parquet file.
        repo_id: HuggingFace dataset repository ID for percentiles.
        token: HF API token. If None, loaded from .env / HF_TOKEN env var.
    """
    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:push_chip_coverage", repo_id=repo_id):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(parquet_path),
            path_in_repo=f"{HF_DATA_PREFIX}/chip_coverage.parquet",
            repo_id=repo_id,
            repo_type="dataset",
        )


def pull_ld_proxy_table(
    chip: str,
    build: str,
    local_dir: Path,
    panel: str = "1000g",
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
) -> Path | None:
    """Download an LD-proxy table parquet from the prs-percentiles HF repo.

    Args:
        chip: Chip identifier (e.g. ``"gsa_v3"``).
        build: Genome build (``"GRCh37"`` or ``"GRCh38"``).
        local_dir: Directory to save the downloaded parquet file.
        panel: Reference panel identifier (default ``"1000g"``).
        repo_id: HuggingFace dataset repository ID for percentiles.
        token: HF API token. If None, loaded from .env / HF_TOKEN env var.

    Returns:
        Path to the downloaded file, or None if not available in the repo yet.
    """
    import logging

    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    resolved_token = _resolve_token(token)
    filename = f"{panel}_ld_proxy_{chip}_{build}.parquet"
    with start_action(action_type="hf:pull_ld_proxy_table", chip=chip, build=build, panel=panel, repo_id=repo_id):
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            return _pull_flat(
                repo_id=repo_id,
                hf_path=f"{HF_DATA_PREFIX}/{filename}",
                local_dir=local_dir,
                token=resolved_token,
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            logging.getLogger(__name__).debug(
                "LD proxy table %s not found on HF (%s)", filename, repo_id,
            )
            return None


def push_ld_proxy_table(
    parquet_path: Path,
    chip: str,
    build: str,
    panel: str = "1000g",
    repo_id: str = DEFAULT_HF_PERCENTILES_REPO,
    token: str | None = None,
) -> None:
    """Upload an LD-proxy table parquet to the prs-percentiles HF repo.

    Args:
        parquet_path: Local path to the LD-proxy table parquet file.
        chip: Chip identifier (e.g. ``"gsa_v3"``).
        build: Genome build (``"GRCh37"`` or ``"GRCh38"``).
        panel: Reference panel identifier (default ``"1000g"``).
        repo_id: HuggingFace dataset repository ID for percentiles.
        token: HF API token. If None, loaded from .env / HF_TOKEN env var.
    """
    resolved_token = _resolve_token(token)
    filename = f"{panel}_ld_proxy_{chip}_{build}.parquet"
    with start_action(action_type="hf:push_ld_proxy_table", chip=chip, build=build, panel=panel, repo_id=repo_id):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(parquet_path),
            path_in_repo=f"{HF_DATA_PREFIX}/{filename}",
            repo_id=repo_id,
            repo_type="dataset",
        )


def _generate_catalog_dataset_card(
    metadata_dir: Path,
    scores_dir: Path,
    repo_id: str,
) -> str:
    """Generate a HuggingFace dataset card for the combined PGS Catalog dataset.

    Includes statistics and timestamps for both cleaned metadata and scoring
    file parquets.
    """
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    now_human = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    metadata_lines: list[str] = []
    n_unique_pgs = 0
    for filename in CLEANED_PARQUET_FILES:
        p = metadata_dir / filename
        if p.exists():
            df = pl.read_parquet(p)
            cols = ", ".join(f"`{c}`" for c in df.columns[:8])
            if len(df.columns) > 8:
                cols += f", ... ({len(df.columns)} total)"
            metadata_lines.append(
                f"| `metadata/{filename}` | {df.height:,} | {len(df.columns)} | {cols} |"
            )
            if filename == "scores.parquet" and "pgs_id" in df.columns:
                n_unique_pgs = df["pgs_id"].n_unique()

    metadata_table = "\n".join(metadata_lines) if metadata_lines else "| — | — | — | — |"

    scoring_parquets = sorted(scores_dir.glob("*_hmPOS_*.parquet"))
    scoring_parquets = [p for p in scoring_parquets if p.name != "conversion_failures.parquet"]
    n_scoring = len(scoring_parquets)
    total_scoring_bytes = sum(p.stat().st_size for p in scoring_parquets)
    total_scoring_gb = total_scoring_bytes / (1024 ** 3)

    genome_build = "GRCh38"
    if scoring_parquets:
        name = scoring_parquets[0].name
        if "GRCh37" in name:
            genome_build = "GRCh37"

    example_files = ", ".join(f"`{p.name}`" for p in scoring_parquets[:3])
    if n_scoring > 3:
        example_files += f", ... ({n_scoring:,} files total)"

    if n_scoring > 100_000:
        size_cat = "1M<n<10M"
    elif n_scoring > 10_000:
        size_cat = "100K<n<1M"
    elif n_scoring > 1_000:
        size_cat = "10K<n<100K"
    else:
        size_cat = "1K<n<10K"

    return f"""---
license: cc-by-4.0
task_categories:
  - tabular-classification
  - tabular-regression
tags:
  - biology
  - genomics
  - polygenic-risk-scores
  - pgs-catalog
  - genetics
  - health
  - polars
  - parquet
pretty_name: PGS Catalog — Scoring Files & Metadata (Parquet)
size_categories:
  - {size_cat}
source_datasets:
  - PGS Catalog (https://www.pgscatalog.org/)
---

# PGS Catalog — Scoring Files & Cleaned Metadata

Complete mirror of [PGS Catalog](https://www.pgscatalog.org/) scoring files converted to
Apache Parquet format, together with cleaned and normalised metadata tables.

Built automatically by the [`just-prs`](https://github.com/longevity-genie/just-prs) pipeline.

**Last updated:** {now_human}

## Release Statistics

| Metric | Value |
|--------|-------|
| Scoring file parquets | **{n_scoring:,}** |
| Unique PGS IDs (metadata) | **{n_unique_pgs:,}** |
| Genome build | **{genome_build}** |
| Total scoring data size | **{total_scoring_gb:.1f} GB** |
| Release timestamp | `{now}` |

## Files

### Metadata (`data/metadata/`)

Cleaned and normalised PGS Catalog metadata tables.

| File | Rows | Columns | Key columns |
|------|------|---------|-------------|
{metadata_table}

### Scoring files (`data/scores/`)

Individual scoring weight files, one parquet per PGS ID.
Each file contains variant-level effect weights with harmonised positions.

| Info | Value |
|------|-------|
| Total files | {n_scoring:,} |
| Naming pattern | `{{PGS_ID}}_hmPOS_{genome_build}.parquet` |
| Compression | zstd (level 9) |
| Examples | {example_files} |

## Metadata Cleanup Pipeline

The raw PGS Catalog CSVs undergo several transformations:

1. **Column renaming** — verbose PGS column names (e.g. `Polygenic Score (PGS) ID`) are mapped to
   short `snake_case` equivalents (`pgs_id`).
2. **Genome build normalization** — 9 raw build variants (`hg19`, `hg37`, `hg38`, `NCBI36`, `hg18`,
   `NCBI35`, `GRCh37`, `GRCh38`, `NR`) are mapped to canonical values: `GRCh37`, `GRCh38`, `GRCh36`, or `NR`.
3. **Metric string parsing** — performance metrics stored as strings like `"1.55 [1.52,1.58]"` or
   `"-0.7 (0.15)"` are parsed into structured numeric columns (`*_estimate`, `*_ci_lower`, `*_ci_upper`, `*_se`)
   for OR, HR, Beta, AUROC, and C-index.
4. **Performance flattening** — performance metrics are joined with evaluation sample sets to include
   sample size (`n_individuals`) and ancestry (`ancestry_broad`).
5. **Best performance selection** — `best_performance.parquet` contains one row per PGS ID, selecting
   the evaluation with the largest sample size (with a preference for European-ancestry cohorts).

## Scoring File Schema

Each scoring parquet contains variant-level data from the PGS Catalog harmonised files:

- `rsID` — dbSNP rsID
- `chr_name` / `chr_position` — chromosome and position (original)
- `effect_allele` / `other_allele` — alleles
- `effect_weight` — variant weight (beta, log-OR, etc.)
- `hm_chr` / `hm_pos` — harmonised chromosome and position ({genome_build})
- `hm_inferOtherAllele` — inferred other allele during harmonisation
- PGS header metadata is embedded as file-level Parquet metadata under the key `pgs_catalog_header`.
- In `data/metadata/scores.parquet`, `ftp_link` points to the parquet mirror in this
  dataset (`data/scores/...parquet`) for fast parquet-first loading; original EBI links
  are preserved in `ftp_link_ebi`.

## Usage

### Load metadata with polars

```python
import polars as pl
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="{repo_id}",
    filename="data/metadata/scores.parquet",
    repo_type="dataset",
)
scores = pl.read_parquet(path)
print(scores.head())
```

### Load a scoring file

```python
path = hf_hub_download(
    repo_id="{repo_id}",
    filename="data/scores/PGS000001_hmPOS_{genome_build}.parquet",
    repo_type="dataset",
)
weights = pl.read_parquet(path)
print(weights.head())
```

## Source & License

- **Source:** [PGS Catalog](https://www.pgscatalog.org/) (EBI / NHGRI)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Citation:** Lambert, S.A. et al. *The Polygenic Score Catalog as an open database for
  reproducibility and systematic evaluation.* Nature Genetics 53, 420-425 (2021).
  [doi:10.1038/s41588-021-00783-5](https://doi.org/10.1038/s41588-021-00783-5)
"""


def _parquet_filename_expr() -> pl.Expr:
    """Build scoring parquet filename from (pgs_id, genome_build) when possible."""
    valid_build = pl.col("genome_build").is_in(["GRCh37", "GRCh38"])
    return (
        pl.when(valid_build)
        .then(
            pl.col("pgs_id")
            + pl.lit("_hmPOS_")
            + pl.col("genome_build")
            + pl.lit(".parquet")
        )
        .otherwise(pl.lit(None, dtype=pl.Utf8))
    )


def _scores_with_parquet_links(scores_df: pl.DataFrame, repo_id: str) -> pl.DataFrame:
    """Return scores metadata with parquet-first links for the combined HF repo.

    - Preserves original EBI link in ``ftp_link_ebi`` (when present).
    - Sets ``ftp_link`` to the combined-repo parquet URL.
    - Adds ``scoring_parquet_filename`` and ``scoring_parquet_path`` columns.
    """
    out = scores_df
    if "ftp_link" in out.columns and "ftp_link_ebi" not in out.columns:
        out = out.rename({"ftp_link": "ftp_link_ebi"})

    base_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/"
    return out.with_columns(
        _parquet_filename_expr().alias("scoring_parquet_filename"),
    ).with_columns(
        pl.when(pl.col("scoring_parquet_filename").is_not_null())
        .then(pl.lit(f"{HF_DATA_PREFIX}/scores/") + pl.col("scoring_parquet_filename"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("scoring_parquet_path"),
    ).with_columns(
        pl.when(pl.col("scoring_parquet_path").is_not_null())
        .then(pl.lit(base_url) + pl.col("scoring_parquet_path"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("ftp_link"),
    )


def _upload_large_folder_with_retry(
    api: HfApi,
    repo_id: str,
    folder_path: Path,
    repo_type: str = "dataset",
    max_retries: int = HF_UPLOAD_MAX_RETRIES,
    base_delay: int = HF_UPLOAD_RETRY_DELAY_SEC,
) -> None:
    """Call ``api.upload_large_folder`` with automatic retry on network timeouts.

    ``upload_large_folder`` maintains a ``.cache/.huggingface/`` resumability
    cache inside ``folder_path``, so retrying after a transient timeout
    resumes from where it left off without re-uploading completed files.

    Uses exponential backoff: delay doubles each attempt (30s, 60s, 120s, 240s).
    """
    import httpcore
    import httpx

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            api.upload_large_folder(
                repo_id=repo_id,
                repo_type=repo_type,
                folder_path=str(folder_path),
            )
            return
        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.WriteTimeout,
                httpcore.ReadTimeout, httpcore.WriteTimeout,
                httpx.RemoteProtocolError, ConnectionError, TimeoutError) as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = base_delay * (2 ** (attempt - 1))
                log_message(
                    message_type="hf:upload_retry",
                    attempt=attempt,
                    max_retries=max_retries,
                    error=str(exc),
                    retry_delay=delay,
                )
                time.sleep(delay)
            else:
                log_message(
                    message_type="hf:upload_failed",
                    attempts=max_retries,
                    error=str(exc),
                )
    raise last_exc  # type: ignore[misc]


def push_pgs_catalog(
    metadata_dir: Path,
    scores_dir: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
    staging_dir: Path | None = None,
) -> None:
    """Upload scoring file parquets and cleaned metadata to a combined HF dataset.

    Uploads cleaned metadata under ``data/metadata/`` and all scoring parquets
    under ``data/scores/``.  Generates a dataset card (README.md) with release
    statistics and timestamps.

    Scoring files (~5,000+ parquets) are uploaded via ``upload_large_folder``
    which chunks the upload into multiple commits and is resilient to network
    errors, avoiding the ``413 Payload Too Large`` failure that plain
    ``upload_folder`` hits when committing thousands of files in one shot.

    ``upload_large_folder`` does not support ``path_in_repo``, and it writes a
    ``.cache/.huggingface/`` resumability cache **inside** the folder being uploaded.
    To preserve that cache across crashes (so interrupted uploads can resume
    on re-run), the staging tree is written to a **persistent** directory
    derived from ``staging_dir`` rather than a throwaway ``TemporaryDirectory``.
    The staging tree mirrors the target repo layout::

        <staging_dir>/data/metadata/   ← cleaned metadata parquets
        <staging_dir>/data/scores/     ← hard-linked scoring parquets
        <staging_dir>/README.md
        <staging_dir>/.cache/.huggingface/  ← resumability cache (managed by HF)

    The staging dir is cleaned up **only after a successful upload** so that an
    interrupted run can resume from where it left off. It must not be placed
    inside ``scores_dir`` or ``metadata_dir``.

    Args:
        metadata_dir: Directory containing scores.parquet, performance.parquet,
            best_performance.parquet (cleaned metadata).
        scores_dir: Directory containing ``{PGS_ID}_hmPOS_{build}.parquet`` scoring files.
        repo_id: HuggingFace dataset repository ID.
        token: HF API token. If None, loaded from .env / HF_TOKEN env var.
        staging_dir: Persistent staging directory for the upload tree and the
            HF resumability cache. If None, defaults to
            ``scores_dir.parent / "hf_catalog_upload_staging"``.
            Must NOT be a subdirectory of ``scores_dir`` or ``metadata_dir``.
    """
    resolved_token = _resolve_token(token)
    metadata_dir = metadata_dir.resolve()
    scores_dir = scores_dir.resolve()
    if staging_dir is None:
        staging_dir = scores_dir.parent / "hf_catalog_upload_staging"
    staging_dir = staging_dir.resolve()

    if staging_dir == metadata_dir or staging_dir == scores_dir:
        raise ValueError("staging_dir must be separate from metadata_dir and scores_dir")
    if metadata_dir in staging_dir.parents or scores_dir in staging_dir.parents:
        raise ValueError("staging_dir must not be inside metadata_dir or scores_dir")

    with start_action(
        action_type="hf:push_pgs_catalog",
        repo_id=repo_id,
        metadata_dir=str(metadata_dir),
        scores_dir=str(scores_dir),
        staging_dir=str(staging_dir),
    ):
        _configure_hf_timeouts()
        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)

        staged_metadata_dir = staging_dir / HF_DATA_PREFIX / "metadata"
        staged_scores_dir = staging_dir / HF_DATA_PREFIX / "scores"
        staged_metadata_dir.mkdir(parents=True, exist_ok=True)
        staged_scores_dir.mkdir(parents=True, exist_ok=True)

        for name in CLEANED_PARQUET_FILES:
            src = metadata_dir / name
            dst = staged_metadata_dir / name
            if name == "scores.parquet":
                scores_df = pl.read_parquet(src)
                scores_parquet = _scores_with_parquet_links(scores_df, repo_id=repo_id)
                scores_parquet.write_parquet(dst)
            else:
                shutil.copy2(src, dst)

        readme_content = _generate_catalog_dataset_card(staged_metadata_dir, scores_dir, repo_id)
        readme_path = staging_dir / "README.md"
        readme_path.write_text(readme_content)

        source_scores = {
            src_file.name: src_file
            for src_file in scores_dir.glob("*_hmPOS_*.parquet")
            if src_file.name != "conversion_failures.parquet"
        }

        # Drop stale staged files so a resumed upload never publishes parquets
        # that were removed or renamed in the source directory.
        for staged_file in staged_scores_dir.glob("*_hmPOS_*.parquet"):
            if staged_file.name not in source_scores:
                staged_file.unlink()

        # Hard-link scoring parquets into the staged layout to avoid duplicating
        # gigabytes on disk. Refresh a staged file when the source inode changed
        # (e.g. source file was replaced) or when a copy fallback drifted.
        for src_file in source_scores.values():
            dst_file = staged_scores_dir / src_file.name
            refresh_dst = True
            if dst_file.exists():
                try:
                    refresh_dst = not dst_file.samefile(src_file)
                except OSError:
                    src_stat = src_file.stat()
                    dst_stat = dst_file.stat()
                    refresh_dst = (
                        dst_stat.st_size != src_stat.st_size
                        or dst_stat.st_mtime_ns != src_stat.st_mtime_ns
                    )
            if refresh_dst:
                if dst_file.exists():
                    dst_file.unlink()
                try:
                    dst_file.hardlink_to(src_file)
                except FileExistsError:
                    # Another Dagster run may have refreshed the shared staging
                    # tree between exists()/unlink() and hardlink_to().
                    if dst_file.exists() and dst_file.samefile(src_file):
                        continue
                    dst_file.unlink(missing_ok=True)
                    dst_file.hardlink_to(src_file)
                except OSError:
                    if dst_file.exists() and dst_file.samefile(src_file):
                        continue
                    shutil.copy2(src_file, dst_file)

        # upload_large_folder writes .cache/.huggingface/ resumability cache inside
        # staging_dir.  Keeping staging_dir persistent means a crashed upload
        # can resume on re-run without re-hashing or re-uploading completed files.
        # Retry on transient network timeouts — the resumability cache ensures
        # no work is repeated.
        _upload_large_folder_with_retry(
            api=api,
            repo_id=repo_id,
            folder_path=staging_dir,
        )

        # Upload succeeded — remove the staging tree so stale hard-links don't
        # linger on disk.  The .huggingface/ cache is no longer needed.
        shutil.rmtree(staging_dir, ignore_errors=True)


def pull_cleaned_parquets(
    local_dir: Path,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> list[Path]:
    """Download cleaned metadata parquets from the combined PGS Catalog HF dataset.

    Pulls ``scores.parquet``, ``performance.parquet``, and
    ``best_performance.parquet`` from ``data/metadata/`` in the combined
    ``just-dna-seq/pgs-catalog`` repo.  Retries on 429 / transient errors.

    Args:
        local_dir: Directory to save downloaded parquet files.
        repo_id: HuggingFace dataset repository ID.
        token: HF API token. If None, loaded from .env / HF_TOKEN env var.

    Returns:
        List of paths to downloaded parquet files.
    """
    from huggingface_hub.errors import EntryNotFoundError

    resolved_token = _resolve_token(token)
    with start_action(action_type="hf:pull_cleaned_parquets", repo_id=repo_id):
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        for filename in CLEANED_PARQUET_FILES:
            try:
                target = _pull_flat(
                    repo_id=repo_id,
                    hf_path=f"{HF_DATA_PREFIX}/metadata/{filename}",
                    local_dir=local_dir,
                    token=resolved_token,
                )
            except EntryNotFoundError:
                continue
            downloaded.append(target)
        return downloaded


def published_cleaned_metadata_time(
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> float | None:
    """Unix time of the last HF commit that changed ``data/metadata/scores.parquet``.

    One API call, no download. ``None`` when the file is not in the repo.
    An installed catalog compares this with its local copy's mtime to decide
    whether the published list is newer than the one it holds.
    """
    return published_file_time(f"{HF_DATA_PREFIX}/metadata/scores.parquet", repo_id, token)


def published_file_time(
    path_in_repo: str,
    repo_id: str = DEFAULT_HF_CATALOG_REPO,
    token: str | None = None,
) -> float | None:
    """Unix time of the last HF commit that changed one file of the dataset repo.

    One API call, no download. ``None`` when the file is not in the repo.
    """
    resolved_token = _resolve_token(token)
    infos = HfApi(token=resolved_token).get_paths_info(
        repo_id,
        [path_in_repo],
        repo_type="dataset",
        expand=True,
    )
    for info in infos:
        commit = getattr(info, "last_commit", None)
        if commit is not None and commit.date is not None:
            return commit.date.timestamp()
    return None
