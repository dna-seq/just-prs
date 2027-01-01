"""Identity, profile matching, and precomputed PRS lookup."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import polars as pl
import pytest

from just_prs.models import PRSResult
from just_prs.sample_scores import (
    RESTORED_PROFILE_ID,
    UNRESTORED_PROFILE_ID,
    ComputationSource,
    PrecomputedMiss,
    PrecomputedPolicy,
    RuntimeResultRow,
    SampleRecord,
    canonical_sample_id,
    genotype_sha256_v1,
    is_publication_allowed,
    lookup_precomputed_prs,
    match_score_profile,
    resolve_official_prs,
    resolve_sample,
    runtime_row_from_result,
    scoring_fingerprint,
    source_sha256,
    upsert_runtime_results,
    write_runtime_results,
    write_samples,
)
from just_prs.hf import pull_scoring_parquet
from just_prs.sample_scores import fingerprints, identity
from just_prs.sample_scores.fingerprints import scoring_file_fingerprint
from just_prs.sample_scores.models import SCORE_PROFILES
from just_prs.sample_scores.models import PRIVATE_INGEST_ALIASES, published_aliases
from just_prs.sample_scores.publish import PUBLIC_SAMPLE_SPECS
from just_prs.scoring import ensure_scoring_file, resolve_cache_dir, scoring_parquet_path


def _genotypes() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "chrom": ["2", "1", "1"],
            "pos": [20, 10, 11],
            "ref": ["G", "A", "C"],
            "alt": ["T", "T", "G"],
            "genotype": [["G", "T"], ["A", "T"], ["C", "C"]],
        }
    )


def _sample(source_digest: str, genotype_digest: str) -> SampleRecord:
    return SampleRecord(
        sample_id="anton",
        aliases=["Anton"],
        display_name="Anton",
        license="CC0",
        publication_allowed=True,
        consent_basis="public-domain",
        source_sha256=source_digest,
        genotype_sha256_v1=genotype_digest,
    )


def _local_scoring_file(cache_dir: Path, pgs_id: str = "PGS000001") -> str:
    """Put a scoring file in the cache; its fingerprint is what a current published row carries."""
    path = scoring_parquet_path(pgs_id, cache_dir / "scores", "GRCh38")
    path.parent.mkdir(exist_ok=True)
    _scoring_rows().write_parquet(path)
    return scoring_file_fingerprint(path)


def _runtime_row(sample: SampleRecord, fingerprint: str = "fp1") -> RuntimeResultRow:
    return RuntimeResultRow(
        sample_id=sample.sample_id,
        pgs_id="PGS000001",
        scoring_build="GRCh38",
        score_profile_id=UNRESTORED_PROFILE_ID,
        scoring_fingerprint=fingerprint,
        score=0.25,
        variants_matched=10,
        variants_total=12,
        match_rate=10 / 12,
        sample_genotype_sha256=sample.genotype_sha256_v1,
        trait_reported="body mass index",
    )


def test_genotype_hash_is_order_independent() -> None:
    first = genotype_sha256_v1(_genotypes())
    shuffled = _genotypes().select(pl.all().shuffle(seed=1))
    assert genotype_sha256_v1(shuffled) == first


def test_genotype_hash_changes_when_a_call_changes() -> None:
    original = genotype_sha256_v1(_genotypes())
    changed = _genotypes().with_columns(
        pl.when(pl.col("pos") == 10)
        .then(pl.lit(["T", "T"]))
        .otherwise(pl.col("genotype"))
        .alias("genotype")
    )
    assert genotype_sha256_v1(changed) != original


def test_source_hash_hits_copied_file(tmp_path: Path) -> None:
    src = tmp_path / "a.vcf"
    copy = tmp_path / "renamed.vcf"
    src.write_bytes(b"##fileformat=VCFv4.2\n")
    copy.write_bytes(src.read_bytes())
    assert source_sha256(src) == source_sha256(copy)


def test_private_ingest_alias_resolves_locally_without_published_alias() -> None:
    geno = _genotypes()
    digest = genotype_sha256_v1(geno)
    sample = SampleRecord(
        sample_id="o-mom",
        aliases=published_aliases(["oksana", "mom", "o-mother"]),
        display_name="o-mom",
        license="CC-BY-4.0",
        publication_allowed=True,
        consent_basis="owner-authorized-derived-prs",
        source_sha256="e" * 64,
        genotype_sha256_v1=digest,
    )
    assert "oksana" not in sample.aliases
    assert resolve_sample([sample], genotypes=geno, alias="oksana") is not None


def test_alias_does_not_prove_identity(tmp_path: Path) -> None:
    geno = _genotypes()
    digest = genotype_sha256_v1(geno)
    other = tmp_path / "other.vcf"
    other.write_bytes(b"not-anton")
    sample = _sample(source_sha256(other), digest)
    sample.source_sha256 = "aaa" + "b" * 61
    assert resolve_sample([sample], source_path=other, alias="anton") is None
    assert resolve_sample([sample], genotypes=geno, alias="anton") is not None


def test_mislabeled_alias_misses_without_hash_match(tmp_path: Path) -> None:
    vcf = tmp_path / "livia.vcf"
    vcf.write_bytes(b"livia-bytes")
    sample = _sample("c" * 64, "d" * 64)
    assert resolve_sample([sample], source_path=vcf, alias="anton") is None


def test_match_score_profile_wgs_only() -> None:
    unrestored = match_score_profile(
        genome_build="GRCh38",
        reference_restoration=False,
        genotype_input_mode="auto",
    )
    restored = match_score_profile(
        genome_build="GRCh38",
        reference_restoration=True,
        genotype_input_mode="variant_only",
    )
    assert unrestored is not None
    assert unrestored.score_profile_id == UNRESTORED_PROFILE_ID
    assert restored is not None
    assert restored.reference_restoration is True
    assert match_score_profile(
        genome_build="GRCh38",
        reference_restoration=False,
        genotype_input_mode="all_sites",
    ) is None
    assert match_score_profile(
        genome_build="GRCh37",
        reference_restoration=False,
    ) is None


def _scoring_rows() -> pl.DataFrame:
    return pl.DataFrame({
        "hm_chr": ["1", "2"], "hm_pos": [10, 20], "effect_allele": ["A", "C"],
        "other_allele": ["GT", None], "effect_weight": [0.1, -0.2],
    })


def test_scoring_file_fingerprint_is_the_rows_not_the_bytes(tmp_path: Path) -> None:
    """The bug: the same file parsed on two hosts had two fingerprints, so a published result never matched."""
    rows = _scoring_rows()

    def fingerprint(folder: str, frame: pl.DataFrame, **options: object) -> tuple[str, bytes]:
        path = tmp_path / folder / "PGS000001_hmPOS_GRCh38.parquet"
        path.parent.mkdir()
        frame.write_parquet(path, **options)
        return scoring_file_fingerprint(path), path.read_bytes()

    first, first_bytes = fingerprint("a", rows)
    again, other_bytes = fingerprint("b", rows, compression="snappy", row_group_size=1)
    assert first_bytes != other_bytes
    assert first == again
    assert fingerprint("c", rows.with_columns(pl.lit(None, pl.Utf8).alias("hm_match_chr")))[0] == first

    changed = {
        "weight": rows.with_columns(pl.col("effect_weight") + 1e-12),
        "position": rows.with_columns(pl.col("hm_pos") + 1),
        "missing_to_empty": rows.with_columns(pl.col("other_allele").fill_null("")),
        "letters_moved": rows.with_columns(pl.Series("other_allele", ["G", "T"])),
        "column_renamed": rows.rename({"other_allele": "reference_allele"}),
        "row_dropped": rows.head(1),
    }
    digests = {name: fingerprint(name, frame)[0] for name, frame in changed.items()}
    assert len({first, *digests.values()}) == len(changed) + 1, digests


def test_a_remembered_fingerprint_follows_the_file(tmp_path: Path) -> None:
    scores = tmp_path / "scores"
    fingerprint = _local_scoring_file(tmp_path)
    path = scoring_parquet_path("PGS000001", scores, "GRCh38")
    record = tmp_path / "scores.fingerprints" / f"{path.stem}.json"
    assert record.exists()
    assert [p.name for p in scores.iterdir()] == [path.name]
    for broken in ("", "[]", '{"version": 2}'):
        record.write_text(broken)
        assert scoring_file_fingerprint(path) == fingerprint
    _scoring_rows().with_columns(pl.col("effect_weight") * 2).write_parquet(path)
    os.utime(path, ns=(1, 1))
    assert scoring_file_fingerprint(path) != fingerprint


def test_a_mirrored_and_a_parsed_file_have_one_fingerprint(tmp_path: Path) -> None:
    """Hugging Face's copy, written by the pipeline host, against one parsed here from EBI's file."""
    mirrored = pull_scoring_parquet("PGS000001", tmp_path / "mirror")
    parsed = ensure_scoring_file("PGS000001", tmp_path / "parsed")
    assert mirrored is not None
    assert scoring_file_fingerprint(mirrored) == scoring_file_fingerprint(parsed)


def test_a_published_result_is_served_only_against_the_scores_own_file(tmp_path: Path) -> None:
    """The bug: with no scoring file in the cache nothing was compared and any published row was served."""
    reference = ensure_scoring_file("PGS000001", tmp_path / "elsewhere")
    vcf = tmp_path / "anton.vcf"
    vcf.write_bytes(b"anton-source")
    sample = _sample(source_sha256(vcf), genotype_sha256_v1(_genotypes()))
    write_samples([sample], tmp_path)
    keys = {"pgs_id": "PGS000001", "vcf_path": vcf, "cache_dir": tmp_path}
    current = _runtime_row(sample, scoring_file_fingerprint(reference))

    write_runtime_results([current], tmp_path)
    assert lookup_precomputed_prs(**keys, pull=False) is None
    assert not (tmp_path / "scores").exists()
    hit = lookup_precomputed_prs(**keys)
    assert hit is not None and hit.score == current.score
    assert lookup_precomputed_prs(**keys, pull=False) is not None

    shutil.rmtree(tmp_path / "scores")
    write_runtime_results([current.model_copy(update={"scoring_fingerprint": "of-an-older-file"})], tmp_path)
    assert lookup_precomputed_prs(**keys) is None


def test_scoring_fingerprint_is_logical(tmp_path: Path) -> None:
    rows = {
        "hm_chr": ["1", "2"],
        "hm_pos": [10, 20],
        "effect_allele": ["A", "C"],
        "effect_weight": [0.1, -0.2],
        "other_allele": ["G", "T"],
    }
    first = scoring_fingerprint(pl.DataFrame(rows))
    shuffled = pl.DataFrame(rows).reverse()
    assert scoring_fingerprint(shuffled) == first
    changed = pl.DataFrame(rows).with_columns(pl.col("effect_weight") + 0.01)
    assert scoring_fingerprint(changed) != first


def test_lookup_hit_and_profile_miss(tmp_path: Path) -> None:
    vcf = tmp_path / "anton.vcf"
    vcf.write_bytes(b"anton-source")
    geno = _genotypes()
    sample = _sample(source_sha256(vcf), genotype_sha256_v1(geno))
    write_samples([sample], tmp_path)
    write_runtime_results([_runtime_row(sample, _local_scoring_file(tmp_path))], tmp_path)

    hit = lookup_precomputed_prs(
        pgs_id="PGS000001",
        vcf_path=vcf,
        alias="anton",
        cache_dir=tmp_path,
        pull=False,
    )
    assert hit is not None
    assert hit.score == 0.25
    assert hit.computation_source == ComputationSource.PRECOMPUTED.value
    assert hit.score_profile_id == UNRESTORED_PROFILE_ID

    miss = lookup_precomputed_prs(
        pgs_id="PGS000001",
        vcf_path=vcf,
        reference_restoration=True,
        cache_dir=tmp_path,
        pull=False,
    )
    assert miss is None


def test_lookup_misses_unknown_genome(tmp_path: Path) -> None:
    vcf = tmp_path / "stranger.vcf"
    vcf.write_bytes(b"unknown")
    sample = _sample("e" * 64, "f" * 64)
    write_samples([sample], tmp_path)
    write_runtime_results([_runtime_row(sample)], tmp_path)
    assert lookup_precomputed_prs(
        pgs_id="PGS000001",
        vcf_path=vcf,
        cache_dir=tmp_path,
        pull=False,
    ) is None


def test_fingerprint_mismatch_misses(tmp_path: Path) -> None:
    vcf = tmp_path / "anton.vcf"
    vcf.write_bytes(b"anton-source")
    geno = _genotypes()
    sample = _sample(source_sha256(vcf), genotype_sha256_v1(geno))
    write_samples([sample], tmp_path)
    write_runtime_results([_runtime_row(sample, fingerprint="published")], tmp_path)
    scores = tmp_path / "scores"
    scores.mkdir()
    pl.DataFrame(
        {
            "hm_chr": ["1"],
            "hm_pos": [1],
            "effect_allele": ["A"],
            "effect_weight": [0.2],
        }
    ).write_parquet(scores / "PGS000001_hmPOS_GRCh38.parquet")
    assert lookup_precomputed_prs(
        pgs_id="PGS000001",
        vcf_path=vcf,
        cache_dir=tmp_path,
        scores_cache=scores,
        pull=False,
    ) is None


def test_resolve_official_prs_policy(tmp_path: Path) -> None:
    vcf = tmp_path / "anton.vcf"
    vcf.write_bytes(b"anton-source")
    geno = _genotypes()
    sample = _sample(source_sha256(vcf), genotype_sha256_v1(geno))
    write_samples([sample], tmp_path)
    write_runtime_results([_runtime_row(sample, _local_scoring_file(tmp_path))], tmp_path)

    computed = PRSResult(
        pgs_id="PGS000001",
        score=9.0,
        variants_matched=1,
        variants_total=1,
        match_rate=1.0,
    )

    auto = resolve_official_prs(
        policy=PrecomputedPolicy.AUTO,
        pgs_id="PGS000001",
        vcf_path=vcf,
        cache_dir=tmp_path,
        compute=lambda: computed,
    )
    assert auto.score == 0.25

    forced = resolve_official_prs(
        policy=PrecomputedPolicy.OFF,
        pgs_id="PGS000001",
        vcf_path=vcf,
        cache_dir=tmp_path,
        compute=lambda: computed,
    )
    assert forced.score == 9.0
    assert forced.computation_source == ComputationSource.COMPUTED.value

    with pytest.raises(PrecomputedMiss):
        resolve_official_prs(
            policy=PrecomputedPolicy.REQUIRE,
            pgs_id="PGS999999",
            vcf_path=vcf,
            cache_dir=tmp_path,
            compute=lambda: computed,
        )


def test_canonical_sample_id_maps_oksana_only() -> None:
    assert canonical_sample_id("oksana") == "o-mom"
    assert canonical_sample_id("Anton") == "anton"
    assert canonical_sample_id("mom") == "o-mom"
    assert canonical_sample_id("stranger") == "stranger"


def test_a_result_of_another_engine_version_is_computed_not_served(tmp_path: Path) -> None:
    """The bug: the table published in 2026-08 (just-prs 0.9.0) was served after the engines changed.

    The scoring file's fingerprint does not say so.
    """
    vcf = tmp_path / "anton.vcf"
    vcf.write_bytes(b"anton-source")
    sample = _sample(source_sha256(vcf), genotype_sha256_v1(_genotypes()))
    write_samples([sample], tmp_path)
    keys = {"pgs_id": "PGS000001", "vcf_path": vcf, "cache_dir": tmp_path}
    fresh = PRSResult(pgs_id="PGS000001", score=9.0, variants_matched=1, variants_total=1, match_rate=1.0)
    row = _runtime_row(sample, _local_scoring_file(tmp_path))
    write_runtime_results([row], tmp_path)
    assert lookup_precomputed_prs(**keys, pull=False) is not None
    write_runtime_results([row.model_copy(update={"score_algorithm_version": "1"})], tmp_path)
    assert lookup_precomputed_prs(**keys, pull=False) is None
    auto = resolve_official_prs(policy=PrecomputedPolicy.AUTO, compute=lambda: fresh, **keys)
    assert (auto.score, auto.computation_source) == (9.0, ComputationSource.COMPUTED.value)
    with pytest.raises(PrecomputedMiss):
        resolve_official_prs(policy=PrecomputedPolicy.REQUIRE, compute=lambda: fresh, **keys)


def test_a_genome_is_not_hashed_when_no_published_row_could_match(tmp_path: Path) -> None:
    """Hashing reads every row of the genome, and the UI looks up once per score.

    The frame here cannot be hashed (no ``ref``), so a lookup that tries raises.
    """
    sample = _sample("a" * 64, "b" * 64)
    write_samples([sample], tmp_path)
    unhashable = pl.LazyFrame({"chrom": ["1"], "pos": [1]})
    keys = {"genotypes_lf": unhashable, "cache_dir": tmp_path, "pull": False}
    row = _runtime_row(sample)
    write_runtime_results([row.model_copy(update={"score_algorithm_version": "1"})], tmp_path)
    assert lookup_precomputed_prs(pgs_id="PGS000001", **keys) is None
    write_runtime_results([row], tmp_path)
    assert lookup_precomputed_prs(pgs_id="PGS000002", **keys) is None
    with pytest.raises(ValueError, match="missing columns"):
        lookup_precomputed_prs(pgs_id="PGS000001", **keys)


def test_genotype_hash_keeps_the_published_format() -> None:
    """The published digests are of a call as polars prints it, not of sorted alleles.

    The bytes are written out here: a display setting or a polars release must not move them.
    """
    long = "ACGT" * 10
    frame = pl.DataFrame(
        {
            "chrom": ["chrX", "2", "chr1", "chrUn_1", "10", "chrM"],
            "pos": [5, 7, 9, 1, 3, 4],
            "ref": ["A", "C", "G", "T", long, None],
            "alt": ["G", "T", "A", "C", "A", "T"],
            "genotype": [["G"], ["T", "C"], None, [], [long, "A"], ["T", None]],
        }
    )

    def call(*alleles: str) -> str:
        return f"shape: ({len(alleles)},)\nSeries: '' [str]\n[\n" + "".join(f"\t{a}\n" for a in alleles) + "]"

    lines = [
        "genotype_sha256_v1\t1\tpublic-wgs-pass-v1",
        "1\t9\tG\tA\t.",
        "2\t7\tC\tT\t" + call('"T"', '"C"'),
        f"10\t3\t{long}\tA\t" + call(f'"{long[:30]}…', '"A"'),
        "X\t5\tA\tG\t" + call('"G"'),
        "MT\t4\tNone\tT\t" + call('"T"', "null"),
        "Un_1\t1\tT\tC\t" + call(),
    ]
    expected = hashlib.sha256("".join(f"{line}\n" for line in lines).encode()).hexdigest()
    with pl.Config(fmt_str_lengths=100, tbl_formatting="ASCII_FULL"):
        assert genotype_sha256_v1(frame) == expected
    assert genotype_sha256_v1(frame.lazy()) == expected


def test_anton_hashes_to_the_published_digest() -> None:
    """The real genome against the digest published for it on Hugging Face."""
    genome = resolve_cache_dir() / "test-data" / "antonkulaga_pass_normalized.parquet"
    if not genome.exists():
        pytest.skip("anton's normalized genome is not cached")
    assert genotype_sha256_v1(pl.scan_parquet(genome)) == (
        "cc339fb54c647b429e402b828e7135fe0798822e40f4c278f5f26e3d7b0bc794"
    )


@pytest.mark.parametrize("as_path", [False, True])
def test_one_genome_is_hashed_once_for_many_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, as_path: bool,
) -> None:
    genome = tmp_path / "genome.parquet"
    _genotypes().write_parquet(genome)
    sample = _sample("a" * 64, genotype_sha256_v1(_genotypes()))
    write_samples([sample], tmp_path)
    row = _runtime_row(sample)
    ids = ["PGS000001", "PGS000002", "PGS000003"]
    write_runtime_results([
        row.model_copy(update={"pgs_id": pgs_id, "scoring_fingerprint": _local_scoring_file(tmp_path, pgs_id)})
        for pgs_id in ids
    ], tmp_path)
    hashed = []
    monkeypatch.setattr(
        identity, "genotype_sha256_v1", lambda frame: hashed.append(1) or genotype_sha256_v1(frame)
    )
    genotypes = {"genotypes_parquet": genome} if as_path else {"genotypes_lf": pl.scan_parquet(genome)}
    for pgs_id in ids:
        hit = lookup_precomputed_prs(pgs_id=pgs_id, cache_dir=tmp_path, pull=False, **genotypes)
        assert hit is not None and hit.pgs_id == pgs_id
    assert len(hashed) == 1

    # Another genome is another digest: a new frame, or the file rewritten.
    changed = _genotypes().with_columns(pl.col("pos") + 1)
    changed.write_parquet(genome)
    os.utime(genome, ns=(1, 1))
    if not as_path:
        genotypes = {"genotypes_lf": changed.lazy()}
    assert lookup_precomputed_prs(pgs_id=ids[0], cache_dir=tmp_path, pull=False, **genotypes) is None
    assert len(hashed) == 2


def test_the_scored_frame_not_the_file_beside_it_says_whose_genome_it_is(tmp_path: Path) -> None:
    genome = tmp_path / "genome.parquet"
    _genotypes().write_parquet(genome)
    sample = _sample("a" * 64, genotype_sha256_v1(_genotypes()))
    write_samples([sample], tmp_path)
    write_runtime_results([_runtime_row(sample, _local_scoring_file(tmp_path))], tmp_path)
    keys = {"pgs_id": "PGS000001", "vcf_path": genome, "cache_dir": tmp_path, "pull": False}
    assert lookup_precomputed_prs(**keys) is not None
    assert lookup_precomputed_prs(genotypes_lf=pl.scan_parquet(genome), **keys) is not None
    part = pl.scan_parquet(genome).filter(pl.col("chrom") == "1")
    assert lookup_precomputed_prs(genotypes_lf=part, **keys) is None


def test_a_cut_identity_cache_is_rebuilt(tmp_path: Path) -> None:
    vcf = tmp_path / "anton.vcf"
    vcf.write_bytes(b"anton-source")
    cache = identity.identity_cache_path(tmp_path)
    cache.parent.mkdir(parents=True)
    cache.write_text('[{"path": "/x", ')
    assert identity.cached_source_sha256(vcf, tmp_path) == source_sha256(vcf)
    assert [Path(record["path"]).name for record in json.loads(cache.read_text())] == ["anton.vcf"]
    assert list(cache.parent.iterdir()) == [cache]


def test_private_and_unknown_labels_are_not_published() -> None:
    assert is_publication_allowed("anton") is True
    assert is_publication_allowed("livia") is True
    assert is_publication_allowed("oksana") is True
    assert is_publication_allowed("o-mom") is True
    assert is_publication_allowed("o-dad") is True
    assert is_publication_allowed("o-son1") is True
    assert is_publication_allowed("o-son2") is True
    assert is_publication_allowed("o-daughter") is True
    assert is_publication_allowed("stranger") is False
    assert PUBLIC_SAMPLE_SPECS["o-mom"].publication_allowed is True
    assert "oksana" in PUBLIC_SAMPLE_SPECS["o-mom"].aliases
    assert "oksana" not in published_aliases(PUBLIC_SAMPLE_SPECS["o-mom"].aliases)
    assert "oksana" in PRIVATE_INGEST_ALIASES


def test_runtime_row_from_result_keeps_coverage_counters() -> None:
    sample = _sample("a" * 64, "b" * 64)
    result = PRSResult(
        pgs_id="PGS000001",
        score=0.5,
        variants_matched=8,
        variants_total=10,
        match_rate=0.8,
        variants_observed=7,
        variants_assumed_hom_ref=1,
        variants_unscorable_absent=2,
        variants_no_call=0,
        weight_mass_matched=1.5,
        weight_mass_total=2.0,
        weight_mass_coverage=0.75,
        genotype_input_mode="variant_only",
    )
    row = runtime_row_from_result(
        result,
        sample=sample,
        profile=SCORE_PROFILES[UNRESTORED_PROFILE_ID],
        scoring_fingerprint_value="fp1",
        reference_universe_fp=None,
        just_prs_version="0.0.0",
        computed_at="2026-08-16T00:00:00+00:00",
    )
    assert row.variants_unscorable_absent == 2
    assert row.variants_assumed_hom_ref == 1
    assert row.weight_mass_coverage == 0.75
    assert row.sample_genotype_sha256 == sample.genotype_sha256_v1


def test_upsert_runtime_results_replaces_same_key(tmp_path: Path) -> None:
    sample = _sample("a" * 64, "b" * 64)
    first = _runtime_row(sample, fingerprint="fp1")
    first.score = 0.1
    upsert_runtime_results([first], tmp_path)
    second = _runtime_row(sample, fingerprint="fp1")
    second.score = 0.9
    upsert_runtime_results([second], tmp_path)
    other = _runtime_row(sample, fingerprint="fp2")
    other.pgs_id = "PGS000002"
    upsert_runtime_results([other], tmp_path)
    frame = pl.read_parquet(tmp_path / "sample_scores" / "runtime_results.parquet")
    assert frame.height == 2
    kept = frame.filter(pl.col("pgs_id") == "PGS000001")
    assert kept["score"][0] == 0.9


def test_lookup_skips_quarantined_pgs(tmp_path: Path) -> None:
    vcf = tmp_path / "anton.vcf"
    vcf.write_bytes(b"anton-source")
    geno = _genotypes()
    sample = _sample(source_sha256(vcf), genotype_sha256_v1(geno))
    write_samples([sample], tmp_path)
    write_runtime_results([_runtime_row(sample, _local_scoring_file(tmp_path))], tmp_path)
    assert lookup_precomputed_prs(pgs_id="PGS000001", vcf_path=vcf, cache_dir=tmp_path, pull=False) is not None
    flags = tmp_path / "metadata"
    flags.mkdir()
    pl.DataFrame(
        {
            "pgs_id": ["PGS000001"],
            "flag": ["canary_collapsed_percentile"],
            "severity": ["ERROR"],
            "exclude_from_catalog": [True],
            "n_canary_samples": [2],
            "n_extreme": [2],
            "min_percentile": [0.0],
            "max_percentile": [0.0],
            "median_abs_z": [8.0],
            "median_match_rate": [0.2],
            "reason": ["collapsed"],
        }
    ).write_parquet(flags / "catalog_scoring_flags.parquet")
    assert lookup_precomputed_prs(
        pgs_id="PGS000001",
        vcf_path=vcf,
        cache_dir=tmp_path,
        pull=False,
    ) is None


def test_lookup_hits_both_profiles_when_fingerprints_match(tmp_path: Path) -> None:
    vcf = tmp_path / "anton.vcf"
    vcf.write_bytes(b"anton-source")
    geno = _genotypes()
    sample = _sample(source_sha256(vcf), genotype_sha256_v1(geno))
    write_samples([sample], tmp_path)
    unrestored = _runtime_row(sample, _local_scoring_file(tmp_path))
    restored = unrestored.model_copy(
        update={"score_profile_id": RESTORED_PROFILE_ID, "score": 0.5}
    )
    write_runtime_results([unrestored, restored], tmp_path)
    hit_off = lookup_precomputed_prs(
        pgs_id="PGS000001",
        vcf_path=vcf,
        reference_restoration=False,
        cache_dir=tmp_path,
        pull=False,
    )
    hit_on = lookup_precomputed_prs(
        pgs_id="PGS000001",
        vcf_path=vcf,
        reference_restoration=True,
        cache_dir=tmp_path,
        pull=False,
    )
    assert hit_off is not None and hit_off.score == 0.25
    assert hit_on is not None and hit_on.score == 0.5


def test_fingerprint_of_a_formula_score_moves_and_no_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A result summed additively before #23 misses; every other score keeps its digest."""
    from just_prs.sample_scores.fingerprints import _models_formula, scoring_file_fingerprint

    rows = {"hm_chr": ["1"], "hm_pos": [10], "effect_allele": ["A"], "effect_weight": [0.1]}
    plain = tmp_path / "plain" / "PGS000001_hmPOS_GRCh38.parquet"
    flagged_false = tmp_path / "false" / "PGS000001_hmPOS_GRCh38.parquet"
    formula = tmp_path / "formula" / "PGS000001_hmPOS_GRCh38.parquet"
    for path, extra in ((plain, {}), (flagged_false, {"is_recessive": ["False"]}), (formula, {"is_recessive": ["True"]})):
        path.parent.mkdir()
        pl.DataFrame({**rows, **extra}).write_parquet(path)
    assert not _models_formula(plain)
    assert not _models_formula(flagged_false)
    assert _models_formula(formula)

    with_formula = scoring_file_fingerprint(formula), scoring_file_fingerprint(flagged_false)
    monkeypatch.setattr(fingerprints, "_models_formula", lambda _path: False)
    assert scoring_file_fingerprint(formula) != with_formula[0]
    assert scoring_file_fingerprint(flagged_false) == with_formula[1]


def test_a_published_result_carries_the_sex_its_genotypes_show(tmp_path: Path) -> None:
    """A prevalence for one sex needs it (#22); without genotypes that show it, it is not guessed."""
    from just_prs.karyotype import Karyotype, infer_karyotype

    def rows(chrom: str, n: int, het_every: int) -> dict[str, list]:
        het = [het_every > 0 and i % het_every == 0 for i in range(n)]
        return {
            "chrom": [chrom] * n, "pos": [20_000_000 + 1000 * i for i in range(n)], "ref": ["A"] * n, "alt": ["G"] * n,
            "GT": ["0/1" if h else "1/1" for h in het], "genotype": [["A", "G"] if h else ["G", "G"] for h in het],
        }

    man = pl.concat([pl.DataFrame(rows("1", 20_000, 2)), pl.DataFrame(rows("X", 5_000, 0)), pl.DataFrame(rows("Y", 300, 0))])
    expected = infer_karyotype(man.lazy(), "GRCh38").karyotype
    assert expected == Karyotype.XY
    no_gt = man.drop("GT")
    sample = _sample("e" * 64, genotype_sha256_v1(man))
    assert genotype_sha256_v1(no_gt) == sample.genotype_sha256_v1
    write_samples([sample], tmp_path)
    write_runtime_results([_runtime_row(sample, _local_scoring_file(tmp_path))], tmp_path)

    for frame, karyotype in ((no_gt, None), (man, expected.value)):
        hit = lookup_precomputed_prs(pgs_id="PGS000001", genotypes_lf=frame.lazy(), cache_dir=tmp_path, pull=False)
        assert hit is not None and hit.karyotype == karyotype
