"""Tests for HuggingFace metadata/link helpers."""

from pathlib import Path

import polars as pl
import pytest

from just_prs.hf import _scores_with_parquet_links


def test_scores_with_parquet_links_rewrites_ftp_link_to_hf_parquet() -> None:
    """Combined-repo metadata should expose parquet-first scoring links."""
    repo_id = "just-dna-seq/pgs-catalog"
    scores_df = pl.DataFrame(
        {
            "pgs_id": ["PGS000001"],
            "genome_build": ["GRCh38"],
            "ftp_link": ["https://ftp.ebi.ac.uk/example/PGS000001_hmPOS_GRCh38.txt.gz"],
        }
    )

    out = _scores_with_parquet_links(scores_df, repo_id=repo_id)
    row = out.row(0, named=True)

    assert row["ftp_link_ebi"] == "https://ftp.ebi.ac.uk/example/PGS000001_hmPOS_GRCh38.txt.gz"
    assert row["scoring_parquet_filename"] == "PGS000001_hmPOS_GRCh38.parquet"
    assert row["scoring_parquet_path"] == "data/scores/PGS000001_hmPOS_GRCh38.parquet"
    assert row["ftp_link"] == (
        "https://huggingface.co/datasets/just-dna-seq/pgs-catalog/resolve/main/"
        "data/scores/PGS000001_hmPOS_GRCh38.parquet"
    )


def test_scores_with_parquet_links_handles_non_harmonized_builds() -> None:
    """Rows with non-harmonized builds should keep null parquet references."""
    repo_id = "just-dna-seq/pgs-catalog"
    scores_df = pl.DataFrame(
        {
            "pgs_id": ["PGS000999"],
            "genome_build": ["NR"],
        }
    )

    out = _scores_with_parquet_links(scores_df, repo_id=repo_id)
    row = out.row(0, named=True)

    assert row["scoring_parquet_filename"] is None
    assert row["scoring_parquet_path"] is None
    assert row["ftp_link"] is None


# ---------------------------------------------------------------------------
# Flat HF pulls: zero copies, no nested data/ duplicate, no poisoned cache
# ---------------------------------------------------------------------------


def _nested_parquet_downloader(rows: int = 1):
    """Stand-in for hf_hub_download: lands the file nested, as HF really does.

    ``hf_hub_download(local_dir=X)`` replicates the repo layout under X and
    offers no flat option, which is why a relocation step exists at all.
    """
    def _dl(
        repo_id,
        filename,
        repo_type="dataset",
        local_dir=None,
        token=None,
        revision=None,
    ):
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"pgs_id": ["PGS000001"] * rows}).write_parquet(dest)
        return str(dest)

    return _dl


def test_pull_flat_moves_and_prunes_leaving_one_copy(tmp_path, monkeypatch):
    """The artifact must land flat with the nested mirror gone — zero copies."""
    import just_prs.hf as hf_mod
    from just_prs.hf import _pull_flat

    local = tmp_path / "reference"
    local.mkdir()
    monkeypatch.setattr(hf_mod, "_hf_download_with_retry", _nested_parquet_downloader())

    target = _pull_flat("repo/id", "data/reference/universe.parquet", local, None)

    assert target == local / "universe.parquet"
    assert target.exists()
    assert not (local / "data").exists(), "nested HF mirror must be pruned"
    on_disk = [p for p in local.rglob("*") if p.is_file()]
    assert on_disk == [target], f"expected exactly one copy, found {on_disk}"


def test_pull_flat_refuses_to_publish_a_corrupt_download(tmp_path, monkeypatch):
    """Validation happens before the artifact takes the name others trust."""
    import just_prs.hf as hf_mod
    from just_prs.hf import _pull_flat

    local = tmp_path / "reference"
    local.mkdir()

    def _bad(
        repo_id,
        filename,
        repo_type="dataset",
        local_dir=None,
        token=None,
        revision=None,
    ):
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"PAR1truncated")
        return str(dest)

    monkeypatch.setattr(hf_mod, "_hf_download_with_retry", _bad)

    with pytest.raises(RuntimeError, match="failed validation"):
        _pull_flat("repo/id", "data/reference/universe.parquet", local, None)

    assert not (local / "universe.parquet").exists()
    assert not (local / "data" / "reference" / "universe.parquet").exists(), (
        "a rejected download must be removed so HF re-fetches instead of "
        "serving a bad cache hit"
    )


def test_needs_pull_distinguishes_missing_corrupt_and_good(tmp_path):
    """Existence is not enough: a corrupt artifact must be re-fetched."""
    from just_prs.hf import needs_pull

    missing = tmp_path / "absent.parquet"
    assert needs_pull(missing) is True

    good = tmp_path / "good.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(good)
    assert needs_pull(good) is False
    assert good.exists()

    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"PAR1junk")
    assert needs_pull(corrupt) is True
    assert not corrupt.exists(), "an unreadable artifact must be unlinked so it self-heals"


def test_needs_pull_validates_json_sidecars(tmp_path):
    """Audit summaries are JSON, not parquet — they get validated too."""
    from just_prs.hf import needs_pull

    good = tmp_path / "summary.json"
    good.write_text('{"panel": "1000g"}')
    assert needs_pull(good) is False

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert needs_pull(bad) is True
    assert not bad.exists()


def _failing_downloader(exc: Exception):
    """Stand-in for hf_hub_download that fails as the real one does.

    ``huggingface_hub`` creates the nested parent of ``local_dir/<repo path>``
    before it asks the Hub, so a file that is not published (or a dropped
    connection) leaves an empty ``data/...`` folder behind.
    """
    def _dl(
        repo_id,
        filename,
        repo_type="dataset",
        local_dir=None,
        token=None,
        revision=None,
    ):
        (Path(local_dir) / filename).parent.mkdir(parents=True, exist_ok=True)
        raise exc

    return _dl


def test_pull_flat_prunes_the_nested_folder_when_the_download_raises(tmp_path, monkeypatch):
    """A failed pull leaves nothing under local_dir: no empty data/ for the audit to flag."""
    import just_prs.hf as hf_mod
    from just_prs.hf import _pull_flat

    local = tmp_path / "reference"
    local.mkdir()
    (local / "kept.parquet").write_bytes(b"x")
    monkeypatch.setattr(hf_mod, "_hf_download_with_retry", _failing_downloader(OSError("reset")))

    with pytest.raises(OSError, match="reset"):
        _pull_flat("repo/id", "data/reference/strand_flips.parquet", local, None)

    assert sorted(p.name for p in local.iterdir()) == ["kept.parquet"]


@pytest.mark.parametrize(
    ("module_name", "pull_name", "file_name"),
    [
        ("just_prs.prevalence", "pull_prevalence_from_hf", "trait_prevalence.parquet"),
        ("just_prs.heritability", "pull_heritability_from_hf", "trait_heritability.parquet"),
    ],
)
def test_risk_metadata_pulls_land_one_flat_copy(tmp_path, monkeypatch, module_name, pull_name, file_name):
    """The prevalence and heritability pulls used to copy out of the nested mirror and keep it."""
    import importlib

    import just_prs.hf as hf_mod

    pull = getattr(importlib.import_module(module_name), pull_name)
    local = tmp_path / "metadata"
    monkeypatch.setattr(hf_mod, "_hf_download_with_retry", _nested_parquet_downloader())

    target = pull(local, token="unused")

    assert target == local / file_name
    assert [p for p in local.rglob("*") if p.is_file()] == [target]
    assert not (local / "data").exists()


@pytest.mark.parametrize(
    ("module_name", "pull_name"),
    [
        ("just_prs.prevalence", "pull_prevalence_from_hf"),
        ("just_prs.heritability", "pull_heritability_from_hf"),
    ],
)
def test_risk_metadata_pull_of_an_unpublished_file_returns_none_and_leaves_nothing(
    tmp_path, monkeypatch, module_name, pull_name
):
    import importlib

    from huggingface_hub.errors import EntryNotFoundError

    import just_prs.hf as hf_mod

    pull = getattr(importlib.import_module(module_name), pull_name)
    local = tmp_path / "metadata"
    monkeypatch.setattr(
        hf_mod, "_hf_download_with_retry", _failing_downloader(EntryNotFoundError("404"))
    )

    assert pull(local, token="unused") is None
    assert list(local.iterdir()) == []


@pytest.mark.parametrize(
    ("module_name", "pull_name"),
    [
        ("just_prs.prevalence", "pull_prevalence_from_hf"),
        ("just_prs.heritability", "pull_heritability_from_hf"),
    ],
)
def test_risk_metadata_pull_offline_returns_none_at_once(tmp_path, monkeypatch, module_name, pull_name):
    """Offline, hf_hub_download raises LocalEntryNotFoundError (a FileNotFoundError): the
    catalog falls back to an empty table, so the pull must return None, not retry and raise."""
    import importlib

    from huggingface_hub.errors import LocalEntryNotFoundError

    import just_prs.hf as hf_mod

    calls: list[str] = []

    def _offline(repo_id, filename, repo_type="dataset", local_dir=None, token=None, revision=None):
        calls.append(filename)
        (Path(local_dir) / filename).parent.mkdir(parents=True, exist_ok=True)
        raise LocalEntryNotFoundError("Hub unreachable and no local copy")

    monkeypatch.setattr(hf_mod, "hf_hub_download", _offline)
    monkeypatch.setattr(hf_mod.time, "sleep", lambda _s: None)
    pull = getattr(importlib.import_module(module_name), pull_name)
    local = tmp_path / "metadata"

    assert pull(local, token="unused") is None
    assert len(calls) == 1
    assert list(local.iterdir()) == []


def test_an_unreachable_hub_is_an_error_not_a_missing_file(tmp_path, monkeypatch):
    """A curves pull skips a sidecar that is not published; offline it must fail whole,
    never keep the curves and drop the sidecar."""
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    import just_prs.hf as hf_mod
    from just_prs.hf import HfUnreachableError, pull_reference_distributions

    def _curves_then_offline(repo_id, filename, repo_type="dataset", local_dir=None, token=None, revision=None):
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith("_distributions.parquet"):
            pl.DataFrame({"pgs_id": ["PGS000001"]}).write_parquet(dest)
            return str(dest)
        raise LocalEntryNotFoundError("connection dropped")

    monkeypatch.setattr(hf_mod, "hf_hub_download", _curves_then_offline)
    with pytest.raises(HfUnreachableError):
        pull_reference_distributions(tmp_path / "percentiles", token="unused")
    assert not issubclass(HfUnreachableError, EntryNotFoundError)
