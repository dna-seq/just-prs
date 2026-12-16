"""Boundary between the file reader and scoring, including the published hash profile."""

import gzip
import os
from pathlib import Path

import polars as pl
import pytest

from just_prs.cache_audit import CACHE_MANIFEST, ArtifactClass
from just_prs.canary_audit import CanarySample, _normalized_canary_parquet
from just_prs.normalize import normalize_vcf, read_genotype_provenance
from just_prs.prs import (
    GenotypeInputMode,
    _infer_genotype_input_mode,
    compute_prs,
    compute_prs_duckdb,
    prepare_genotype_tables,
)
from just_prs.sample_scores.identity import genotype_sha256_v1
from just_prs.sample_scores.publish import normalized_public_parquet
from just_prs.vcf import detect_genome_build, read_genotypes


def _write(tmp_path: Path, rows: str, version: str = "4.2") -> Path:
    path = tmp_path / "sample.vcf"
    path.write_text(
        f"##fileformat=VCFv{version}\n"
        "##reference=GRCh38\n"
        '##INFO=<ID=DP,Number=1,Type=Integer,Description="Total depth">\n'
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End">\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n"
        + rows.replace(" ", "\t")
    )
    return path


_CALL = "chr1 101 rs42 C A,G 40 PASS DP=88 GT:DP 2|1:17\n"


def test_published_profile_hash_and_schema(tmp_path: Path) -> None:
    src = _write(tmp_path, _CALL + "chr1 102 . C G . . . GT ./1\n")
    actual = pl.read_parquet(normalized_public_parquet(tmp_path, "s", src)).sort("pos")
    expected = pl.DataFrame({
        "chrom": ["1", "1"], "pos": [101, 102], "ref": ["C", "C"],
        "alt": ["A|G", "G"], "genotype": [["A", "G"], []],
    })
    assert genotype_sha256_v1(actual) == genotype_sha256_v1(expected)
    assert actual.schema == pl.Schema({
        "chrom": pl.String, "start": pl.Int64, "end": pl.Int64, "pos": pl.Int64,
        "rsid": pl.String, "ref": pl.String, "alt": pl.String, "qual": pl.Float64,
        "filter": pl.String, "GT": pl.String, "DP": pl.Int64, "genotype": pl.List(pl.String),
    })
    assert actual["start"].equals(actual["pos"])


def test_block_only_evidence_survives_normalization(tmp_path: Path) -> None:
    src = _write(tmp_path, "chr1 1 . C <NON_REF> . PASS END=99 GT:DP 0/0:30\n" + _CALL)
    out = normalize_vcf(src, tmp_path / "n.parquet")
    assert read_genotype_provenance(out)["absence_means"] == "blocks"
    assert pl.read_parquet(out)["pos"].to_list() == [1, 101]
    for path in (out, src):
        assert _infer_genotype_input_mode(read_genotypes(path)) == GenotypeInputMode.ALL_SITES
    with prepare_genotype_tables({"s": out}) as tables:
        assert tables.mode_for("s") == GenotypeInputMode.ALL_SITES


@pytest.mark.parametrize("duckdb", [False, True])
def test_blocks_prevent_absent_reference_scoring(tmp_path: Path, duckdb: bool) -> None:
    src = _write(tmp_path, "chr1 1 . C <NON_REF> . PASS END=99 GT:DP 0/0:30\n" + _CALL)
    out = normalize_vcf(src, tmp_path / "gvcf.parquet")
    scores = pl.LazyFrame({
        "hm_chr": ["1", "1"], "hm_pos": [101, 201],
        "effect_allele": ["A", "C"], "other_allele": ["C", "A"],
        "reference_allele": ["C", "C"], "effect_weight": [1.0, 10.0],
    })
    if duckdb:
        result = compute_prs_duckdb(vcf_path=out, genotypes_parquet=out, scoring_file=scores, cache_dir=tmp_path)
    else:
        result = compute_prs(vcf_path=out, scoring_file=scores, cache_dir=tmp_path)
    assert result.genotype_input_mode == "all_sites"
    assert result.variants_assumed_hom_ref == 0
    assert result.score == pytest.approx(1.0)


def test_symbolic_alt_fallback() -> None:
    lf = pl.LazyFrame({"alt": ["T|<*>"]})
    assert _infer_genotype_input_mode(lf) == GenotypeInputMode.ALL_SITES


def test_source_ref_and_build(tmp_path: Path) -> None:
    src = _write(tmp_path, _CALL)
    out = normalize_vcf(src, tmp_path / "n.parquet")
    for path in (src, out):
        assert read_genotypes(path).select("ref").collect().item() == "C"
        assert detect_genome_build(path) == "GRCh38"


@pytest.mark.parametrize("version", ["4.2", "4.4"])
def test_x_gt_text_and_ploidy(tmp_path: Path, version: str) -> None:
    src = _write(tmp_path, "X 5000000 . C T . PASS . GT 1\nX 5000001 . C T . PASS . GT 1/1\n" + _CALL, version)
    out = normalize_vcf(src, tmp_path / "n.parquet")
    for path in (src, out):
        assert read_genotypes(path).sort("pos").select("GT").collect()["GT"].to_list() == ["2|1", "1", "1/1"]
    assert read_genotype_provenance(out)["ploidy_model"] == "sex_aware"


def test_split_alleles_are_one_site(tmp_path: Path) -> None:
    src = _write(tmp_path, "1 100 . A C . PASS . GT 1/0\n1 100 . A G . PASS . GT 0/1\n")
    assert read_genotypes(src).select("ref", "alt", "GT").collect().rows() == [("A", "C|G", "1/2")]
    out = normalize_vcf(src, tmp_path / "n.parquet")
    assert pl.read_parquet(out).select("ref", "alt", "GT", "genotype").rows() == [("A", "C|G", "1/2", ["C", "G"])]


def test_mitochondrial_haploid_and_missing(tmp_path: Path) -> None:
    src = _write(tmp_path, "chrM 10 . T C,G . PASS . GT 2\nchrM 11 . T C . PASS . GT .\n")
    out = normalize_vcf(src, tmp_path / "n.parquet")
    assert pl.read_parquet(out).sort("pos").select("chrom", "genotype").rows() == [("MT", ["G"]), ("MT", [])]


def test_gzip_depth_is_format_only(tmp_path: Path) -> None:
    src = _write(tmp_path, _CALL + "chr1 102 . A C . PASS DP=20 GT 0/1\n")
    gz = src.with_suffix(".vcf.gz")
    gz.write_bytes(gzip.compress(src.read_bytes()))
    out = normalized_public_parquet(tmp_path, "s", gz)
    depth = pl.read_parquet(out).sort("pos")["DP"]
    assert depth.dtype == pl.Int64
    assert depth.to_list() == [17, None]
    assert not (out.parent / "s.plain.vcf").exists()


@pytest.mark.parametrize("kind", ["canary", "sample_scores"])
def test_unversioned_newer_cache_is_replaced(tmp_path: Path, kind: str) -> None:
    src = _write(tmp_path, _CALL)
    out = tmp_path / "normalized" / kind / "s.parquet"
    out.parent.mkdir(parents=True)
    pl.DataFrame({"pos": [1]}).write_parquet(out)
    if kind == "canary":
        _normalized_canary_parquet(tmp_path, CanarySample(label="s", vcf_path=src))
    else:
        normalized_public_parquet(tmp_path, "s", src)
    assert pl.read_parquet(out)["pos"].to_list() == [101]
    assert read_genotype_provenance(out)["normalization_version"]


def test_spill_location(tmp_path: Path) -> None:
    src = _write(tmp_path, _CALL)
    read_genotypes(src).collect()
    assert CACHE_MANIFEST["just-vcf"].artifact_class == ArtifactClass.RUNTIME
    assert (Path(os.environ["JUST_VCF_CACHE_DIR"]) / "frames").is_dir()


def test_multiple_samples_need_selection(tmp_path: Path) -> None:
    src = _write(tmp_path, _CALL)
    src.write_text(src.read_text().replace("sample\n", "sample\tsecond\n").rstrip() + "\t0/0:12\n")
    with pytest.raises(ValueError, match="sample="):
        read_genotypes(src).collect()


def test_non_primary_contigs_keep_legacy_spelling(tmp_path: Path) -> None:
    src = _write(tmp_path, "chrUn_test 100 . A C . PASS . GT 0/1\n")
    assert read_genotypes(src).select("chrom").collect().item() == "Un_test"


def test_replacing_input_invalidates_scan(tmp_path: Path) -> None:
    src = _write(tmp_path, _CALL)
    assert read_genotypes(src).select("pos").collect().item() == 101
    _write(tmp_path, _CALL.replace("101", "1000"))
    assert read_genotypes(src).select("pos").collect().item() == 1000


def test_optional_format_fields(tmp_path: Path) -> None:
    src = _write(tmp_path, "1 101 . C A 40 PASS . GT:AD:PL:XX 0/1:10,7:21,0,88:12\n")
    declarations = (
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">\n'
        '##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Phred likelihoods">\n'
        '##FORMAT=<ID=XX,Number=1,Type=Integer,Description="Custom field">\n'
    )
    src.write_text(src.read_text().replace("#CHROM", declarations + "#CHROM"))
    out = normalize_vcf(src, tmp_path / "n.parquet", format_fields=["AD", "PL", "XX"])
    assert pl.read_parquet(out).select("GT", "AD", "PL", "XX").rows() == [("0/1", [10, 7], [21, 0, 88], 12)]


_CONTIGS = {
    "GRCh38": "##contig=<ID=chr1,length=248956422>\n##contig=<ID=chr2,length=242193529>\n##contig=<ID=chr3,length=198295559>\n",
    "GRCh37": "##contig=<ID=1,length=249250621>\n##contig=<ID=2,length=243199373>\n##contig=<ID=3,length=198022430>\n",
}


@pytest.mark.parametrize(("header", "expected"), [
    (_CONTIGS["GRCh38"], "GRCh38"),
    (_CONTIGS["GRCh37"], "GRCh37"),
    ("##reference=file:///ref/hg19.fa\n", "GRCh37"),
    ("##reference=hg19\n" + _CONTIGS["GRCh38"], "GRCh37"),  # a stated build wins over the lengths
    ("", None),
])
def test_build_detection_reads_the_header_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str, expected: str | None,
) -> None:
    """Web apps call it from an event handler: it must not load the genome, and must agree with a load."""
    import just_vcf

    spill = tmp_path / "spill"
    monkeypatch.setenv("JUST_VCF_CACHE_DIR", str(spill))
    path = tmp_path / "sample.vcf"
    path.write_text(
        "##fileformat=VCFv4.2\n" + header
        + '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\n"
    )
    assert detect_genome_build(path) == expected
    assert not list(spill.rglob("*.parquet"))
    assert just_vcf.load(path).facets.select("assembly_label").collect().item() == expected
    assert list(spill.rglob("*.parquet"))  # a load does spill, so the check above can fail
