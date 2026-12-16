"""Consumer-level regressions against the pre-adoption VCF reader."""

import gzip
from pathlib import Path

import polars as pl
import pytest

from just_prs.contributions import extract_prs_contributions
from just_prs.normalize import VcfFilterConfig, normalize_vcf, read_genotype_provenance
from just_prs.prs import GenotypeInputMode, _infer_genotype_input_mode, compute_prs, compute_prs_duckdb
from just_prs.vcf import detect_genome_build, read_genotypes


def _write(tmp_path: Path, rows: str, extra: str = "") -> Path:
    path = tmp_path / "input.vcf"
    path.write_text(
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End">\n'
        + extra
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n"
        + rows.replace(" ", "\t")
    )
    return path


def _scores() -> pl.LazyFrame:
    return pl.LazyFrame({
        "hm_chr": ["1"] * 3, "hm_pos": [1000, 2000, 3000],
        "effect_allele": ["A", "T", "G"], "other_allele": ["G", "C", "A"],
        "effect_weight": [1.0, 10.0, 100.0],
    })


def _deepvariant(tmp_path: Path) -> Path:
    return _write(tmp_path, "1 1000 . A G 50 RefCall . GT 0/0\n1 2000 . C T 50 PASS . GT 0/1\n",
                  "##DeepVariant_version=1.1.0\n")


def test_refcall_only_decides_for_legacy_parquet(tmp_path: Path) -> None:
    from just_prs.ancestry_adapter import loaded_from_genotypes

    raw = _deepvariant(tmp_path)
    normalized = normalize_vcf(raw, tmp_path / "new.parquet")
    legacy = tmp_path / "legacy.parquet"
    pl.read_parquet(normalized).write_parquet(legacy)
    assert _infer_genotype_input_mode(read_genotypes(legacy)) == GenotypeInputMode.ALL_SITES
    for src in (raw, normalized):
        frame = read_genotypes(src).collect().lazy()
        assert _infer_genotype_input_mode(frame) == GenotypeInputMode.VARIANT_ONLY
        loaded = loaded_from_genotypes(frame, "GRCh38")
        assert loaded.facets.select("absence_means").collect().item() == "weak_reference"
    assert read_genotypes(raw).collect_schema().names() == ["chrom", "pos", "ref", "alt", "GT"]


@pytest.mark.parametrize("engine", [compute_prs, compute_prs_duckdb, extract_prs_contributions])
def test_raw_refcall_allows_wgs_restoration(tmp_path: Path, engine) -> None:
    universe = tmp_path / "ref.parquet"
    pl.DataFrame({"chrom": ["1"], "pos": [3000], "ref": ["G"], "ref_source": ["panel"]}).write_parquet(universe)
    kwargs = {"output": tmp_path / "rows.parquet"} if engine is extract_prs_contributions else {}
    result = engine(vcf_path=_deepvariant(tmp_path), scoring_file=_scores(), cache_dir=tmp_path,
                    reference_restoration=True, reference_universe_path=universe, **kwargs)
    assert result.score == pytest.approx(212)


def test_undeclared_depth_is_not_a_filter(tmp_path: Path) -> None:
    path = _write(tmp_path, "1 1000 . A G 50 PASS DP=1 GT 1/1\n1 2000 . C T . . . GT 0/1\n",
                  '##INFO=<ID=DP,Number=1,Type=Integer,Description="Total depth">\n')
    config = VcfFilterConfig(min_depth=10)
    out = tmp_path / "n.parquet"
    frame = pl.read_parquet(normalize_vcf(path, out, config, format_fields=["GT", "DP", "GQ"]))
    assert frame.height == 2
    assert "DP" not in frame.columns and "GQ" not in frame.columns
    for cfg in [VcfFilterConfig(min_qual=5), VcfFilterConfig(pass_filters=["PASS"])]:
        assert pl.read_parquet(normalize_vcf(path, out, cfg))["pos"].to_list() == [1000]


_DP = '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">\n'


def test_declared_but_missing_depth_is_filtered(tmp_path: Path) -> None:
    src = _write(tmp_path, "1 1000 . A G 50 PASS . GT:DP 0/1:.\n", _DP)
    out = normalize_vcf(src, tmp_path / "out.parquet", VcfFilterConfig(min_depth=10))
    assert pl.read_parquet(out).height == 0


@pytest.mark.parametrize("banded", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("engine", [compute_prs, compute_prs_duckdb])
def test_called_block_starts(tmp_path: Path, banded: bool, normalized: bool, engine) -> None:
    rows = (
        "1 1000 . A <NON_REF> 40 . END=1999 GT:DP 0/0:20\n"
        "1 2000 . C T,<NON_REF> 40 PASS . GT:DP 0/1:21\n"
        "1 2001 . G <NON_REF> 40 . END=4000 GT:DP 0/0:25\n"
    ) if banded else (
        "1 1000 . A <NON_REF> 40 . . GT:DP 0/0:20\n"
        "1 2000 . C T,<NON_REF> 40 PASS . GT:DP 0/1:21\n"
        "1 3000 . G <*> 40 . . GT:DP 0/0:25\n"
    )
    src = _write(tmp_path, rows, _DP)
    if normalized:
        src = normalize_vcf(src, tmp_path / "norm.parquet", VcfFilterConfig(min_depth=15, pass_filters=["PASS", "."]))
    result = engine(vcf_path=src, scoring_file=_scores(), cache_dir=tmp_path)
    assert result.genotype_input_mode == "all_sites"
    assert result.variants_matched == (2 if banded else 3)
    assert result.score == pytest.approx(12 if banded else 212)


def test_block_quality_and_no_call(tmp_path: Path) -> None:
    src = _write(tmp_path,
                 "1 1000 . A <NON_REF> 30 PASS END=1500 GT:DP 0/0:2\n"
                 "1 2000 . C <NON_REF> 30 PASS END=2100 GT:DP 0:23\n"
                 "1 3000 . G <NON_REF> 30 PASS END=3100 GT:DP ./.:25\n", _DP)
    gz = tmp_path / "blocks.vcf.gz"
    gz.write_bytes(gzip.compress(src.read_bytes()))
    out = normalize_vcf(gz, tmp_path / "n.parquet", VcfFilterConfig(min_depth=10))
    frame = pl.read_parquet(out).sort("pos")
    assert frame.select("pos", "GT", "DP", "genotype").rows() == [(2000, "0", 23, ["C"]), (3000, "./.", 25, [])]
    for engine in (compute_prs, compute_prs_duckdb):
        assert engine(vcf_path=out, scoring_file=_scores(), cache_dir=tmp_path).score == 0


@pytest.mark.parametrize("reader", ["read", "normalize", "detect"])
def test_reject_non_vcf(tmp_path: Path, reader: str) -> None:
    src = tmp_path / "array.vcf"
    src.write_text("# This data file generated by 23andMe\n# rsid\tchromosome\tposition\tgenotype\nrs1\t1\t1000\tAG\n")
    with pytest.raises(ValueError, match="normalize_array"):
        if reader == "normalize":
            normalize_vcf(src, tmp_path / "n.parquet")
        elif reader == "read":
            read_genotypes(src).collect()
        else:
            detect_genome_build(src)


@pytest.mark.parametrize(("hint", "build"), [
    ("##source=aligner /refs/hg19.fa", "GRCh37"),
    ('##DRAGENCommandLine=<ID=dragen,CommandLineOptions="--ht-reference=/lib37/hg38/">', "GRCh38"),
    ("##source=aligner /refs/lib37/", None),
])
def test_header_build_hints(tmp_path: Path, hint: str, build: str | None) -> None:
    src = _write(tmp_path, "1 1000 . A G 50 PASS . GT 0/1\n", hint + "\n")
    assert detect_genome_build(src) == build
    out = normalize_vcf(src, tmp_path / "n.parquet")
    assert read_genotype_provenance(out).get("genome_build") == build
    assert detect_genome_build(out) == build
    src.write_text(src.read_text().replace("sample\n", "sample\tsecond\n").rstrip() + "\t1/1\n\n")
    assert detect_genome_build(src) == build


def test_cli_describes_pooled_consensus() -> None:
    from just_prs.cli import ancestry_infer

    assert "overlap" in ancestry_infer.__doc__.lower()
    assert "product-of-experts" not in ancestry_infer.__doc__


def test_missing_genotype_declaration_is_not_a_call(tmp_path: Path) -> None:
    src = _write(tmp_path, "1 1000 . A G 50 PASS . DP 10\n", _DP)
    src.write_text("".join(line for line in src.read_text().splitlines(True) if "ID=GT," not in line))
    with pytest.raises(ValueError, match="FORMAT/GT"):
        read_genotypes(src).collect()


def test_symbolic_allele_alone_does_not_override_raw_facet(tmp_path: Path) -> None:
    src = _write(tmp_path, "1 1000 . A G,<NON_REF> 50 PASS . GT 0/1\n")
    assert _infer_genotype_input_mode(read_genotypes(src)) == GenotypeInputMode.VARIANT_ONLY


def test_plot_cache_invalidates_old_reader_results(tmp_path: Path) -> None:
    from just_prs.cli import _vcf_fingerprint

    path = _deepvariant(tmp_path)
    stat = path.stat()
    assert _vcf_fingerprint(path) != f"{stat.st_size}_{int(stat.st_mtime)}"
