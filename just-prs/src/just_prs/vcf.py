"""VCF input through just-vcf and scoring expressions.

just-vcf is imported inside the functions that read a file, never at module level:
its 0.1.0 runs a Polars operation at import, which starts Polars' thread pool. Reflex
forks its server from the process that imported the app, and a fork keeps none of the
pool's threads, so every later Polars call in the server would wait forever.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from eliot import start_action

if TYPE_CHECKING:
    import just_vcf
    from just_vcf.loaders.vcf import Header

# A scan-only marker works even for a gVCF with zero calls after filtering.
BLOCKS_MARKER = "_just_prs_blocks"
VARIANT_ONLY_MARKER = "_just_prs_variant_only"


def _vcf_header(path: Path) -> tuple[just_vcf.Sniffed, Header, str | None]:
    """Require the same VCF formats as the loader. Never load calls to detect a build."""
    import just_vcf
    from just_vcf.assembly import infer_assembly
    from just_vcf.loaders.vcf import FORMATS, read_bcf_header, read_header

    source = just_vcf.sniff(path)
    if source.format not in FORMATS:
        raise ValueError(f"Expected VCF or gVCF, got {source.format or source.outcome.value}. "
                         "Use normalize_array for a consumer genotype export.")
    with just_vcf.open_payload(source) as stream:
        header, _ = (read_bcf_header if source.format == "bcf" else read_header)(stream)
    build = source.build
    if not build:
        for line in header.meta:
            if not line.startswith(("##source=", "##DRAGENCommandLine=", "##reference=", "##assembly=")):
                continue
            if re.search(r"GRCh38|hg38", line, re.IGNORECASE):
                build = "GRCh38"
                break
            if re.search(r"GRCh37|hg19|\bb37\b", line, re.IGNORECASE):
                build = "GRCh37"
                break
    return source, header, build or infer_assembly(header.contigs).label


@lru_cache(maxsize=2)
def _load_version(
    path: Path, version: tuple[int, int, int], spill_dir: str | None, extra: tuple[str, ...],
) -> tuple[just_vcf.Loaded, Header, str | None]:
    """Share lazy spill scans across normalization and repeated scoring.

    A just-vcf load writes the whole genome even on a stats-cache hit. Key
    by source version and spill root so replacements and test caches isolate.
    """
    import just_vcf

    source, header, build = _vcf_header(path)
    if "GT" not in header.format:
        raise ValueError("VCF must declare FORMAT/GT to read sample genotypes")
    keep = [f"format.{key}" for key in extra if key in header.format]
    return just_vcf.load(source, keep_fields=keep), header, build


def _load(path: Path, extra: tuple[str, ...] = ()) -> tuple[just_vcf.Loaded, Header, str | None]:
    stat = path.stat()
    version = stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    return _load_version(path.resolve(), version, os.getenv("JUST_VCF_CACHE_DIR"), extra)


def detect_genome_build(vcf_path: Path | str) -> str | None:
    """Return the facet assembly label or the build saved during normalization."""
    path = Path(vcf_path)
    if path.suffix == ".parquet":
        from just_prs.normalize import read_genotype_provenance

        return read_genotype_provenance(path).get("genome_build")
    return _vcf_header(path)[2]


def _gt_text() -> pl.Expr:
    """Keep source GT, rebuilding haploid and diploid calls when withheld."""
    slots = pl.col("gt").list.eval(pl.element().cast(pl.String).fill_null("."))
    phased = pl.col("phased").list.get(1, null_on_oob=True)
    return pl.coalesce("source_gt", slots.list.join(pl.when(phased).then(pl.lit("|")).otherwise(pl.lit("/"))))


_FORMAT = {
    "GT": _gt_text(),
    "DP": pl.col("dp").cast(pl.Int64),
    "GQ": pl.col("gq").cast(pl.Int32),
    "AD": pl.col("ad").cast(pl.List(pl.Int32)),
    "PS": pl.col("phase_sets").list.drop_nulls().list.first().cast(pl.Int32, strict=False),
    "HQ": pl.col("hq"), "DS": pl.col("dosage"), "GP": pl.col("gp"),
    # The loader represents PL as log10 likelihoods (-PL / 10).
    "PL": pl.col("gl").list.eval((pl.element() * -10).round().cast(pl.Int32)),
    "GL": pl.col("gl"), "FT": pl.col("sample_filters").list.join(";"),
    "CN": pl.col("copy_number"),
}


def _block_starts(
    path: Path, blocks: pl.LazyFrame, schema: pl.Schema, format_fields: list[str],
) -> pl.LazyFrame:
    """Recover the original single-sample records at block starts only.

    The wheel's blocks omit REF, ploidy, FILTER, QUAL and FORMAT/DP. MIN_DP
    is a different measurement. Use its source scan only for files with blocks,
    restricting to the block alleles so a variant at the same POS stays separate.
    """
    from just_vcf.loaders.vcf import scan
    from just_vcf.schema import canonical_chrom_expr

    records = scan(path, info_fields=[], format_fields=format_fields, sample=None)
    candidates = records.filter(
        pl.col("alt").fill_null("").is_in(["<NON_REF>", "<*>", "<CGA_NOCALL>", ".", ""])
    ).with_columns(canonical_chrom_expr("chrom"), pl.col("start").alias("pos"))
    starts = candidates.join(blocks.select("chrom", "pos", "end_pos", "kind"),
                             on=["chrom", "pos"], how="inner")
    called = (pl.col("kind") == "ref") & pl.col("GT").is_in(["0", "0/0", "0|0"])
    ref = pl.col("ref")
    genotype = (
        pl.when(~called.fill_null(False)).then(pl.lit([], dtype=pl.List(pl.String)))
        .when(pl.col("GT") == "0").then(pl.concat_list(ref))
        .otherwise(pl.concat_list(ref, ref))
    )
    return starts.with_columns(
        pl.col("chrom").str.replace("(?i)^chr", ""),
        pl.col("id").alias("rsid"),
        pl.col("end_pos").alias("end"),
        pl.when((pl.col("kind") == "no_call") & ~gt_no_call_expr()).then(pl.lit("./."))
        .otherwise(pl.col("GT")).alias("GT"),
        genotype.alias("genotype"),
    ).select(pl.col(name).cast(dtype) for name, dtype in schema.items())


def load_vcf_frame(path: Path, format_fields: list[str], *, raw: bool = False) -> tuple[pl.LazyFrame, dict[str, str]]:
    """Project the called sites once for both raw scoring and parquet normalization."""
    extra = tuple(field for field in format_fields if field not in _FORMAT)
    loaded, header, build = _load(path, extra)
    # The wheel always creates typed columns, even for undeclared FORMAT fields.
    format_fields = [field for field in format_fields if field in header.format]
    split, symbolic = loaded.calls.select(
        pl.col("split_signal").is_not_null().any(),
        pl.col("alts").list.contains("<*>").any(),
    ).collect().row(0)
    if split:
        import just_vcf

        loaded = just_vcf.rejoin_split(loaded)
    facet = loaded.facets.select(
        "assembly_label", "absence_means", "caller", "caller_version", "vcf_version"
    ).collect()
    if facet.height != 1:
        raise ValueError("Expected a single VCF caller facet for PRS scoring")
    provenance = _provenance(header, facet.row(0, named=True))
    if build:
        provenance["genome_build"] = build
    if "PL" in format_fields:
        source = loaded.facets.select("gl_source").collect().item()
        if source == "gl_over_pl":
            raise ValueError("Cannot recover FORMAT/PL when both GL and PL are declared. Request GL instead.")
        if source != "pl":
            format_fields = [field for field in format_fields if field != "PL"]
    alleles = pl.col("gt_alleles")
    # A partial call is missing, never a haploid observation.
    genotype = pl.when(alleles.list.eval(pl.element().is_null()).list.any().fill_null(True)).then(
        pl.lit([], dtype=pl.List(pl.String))
    ).otherwise(alleles.list.sort())
    fields = [
        (_FORMAT[field] if field in _FORMAT else pl.col("extra").struct.field(f"format.{field}")).alias(field)
        for field in format_fields
    ]
    frame = loaded.calls.select(
        pl.col("chrom").str.replace("(?i)^chr", ""),
        pl.col("pos").cast(pl.Int64).alias("start"),
        pl.col("end_pos").cast(pl.Int64).alias("end"),
        pl.col("pos").cast(pl.Int64),
        pl.col("ids").list.join(";").fill_null("").alias("rsid"),
        pl.col("source_ref").alias("ref"),
        pl.col("alts").list.join("|").alias("alt"),
        pl.col("qual").cast(pl.Float64),
        pl.col("filters").list.join(";").fill_null("").alias("filter"),
        *fields,
        genotype.alias("genotype"),
    )
    if provenance.get("absence_means") == "blocks":
        starts = _block_starts(path, loaded.blocks, frame.collect_schema(), format_fields)
        frame = pl.concat([frame, starts]).sort(["chrom", "pos"])
    if raw:
        frame = frame.select("chrom", "pos", "ref", "alt", "GT")
        # A mixed ALT can contain <*> without a single reference block.
        if symbolic and provenance.get("absence_means") != "blocks":
            frame = frame.with_columns(pl.lit(True).alias(VARIANT_ONLY_MARKER))
    return frame, provenance


def _provenance(header: Header, facet: dict[str, str | None]) -> dict[str, str]:
    keys = {"vcf_version": "vcf_format", "assembly_label": "genome_build"}
    found = {keys.get(k, k): v for k, v in facet.items() if v}
    # The facet omits these header fields and keeps only the SW portion of DRAGEN Version.
    fields = {"##source": "source", "##source_version": "source_version",
              "##referenceSexKaryotype": "declared_karyotype"}
    for line in header.meta:
        key, _, value = line.partition("=")
        if key in fields:
            found.setdefault(fields[key], value)
        if key == "##DRAGENCommandLine" and found.get("caller") == "DRAGEN":
            version = value.partition('Version="')[2].partition('"')[0]
            if version.startswith("SW:"):
                found["caller_version"] = version
    if "caller" not in found and "source" in found:
        found["caller"] = found["source"]
        if "source_version" in found:
            found["caller_version"] = found["source_version"]
    return found


def read_vcf_provenance(path: Path | str) -> dict[str, str]:
    """Caller, build, absence semantics and caller-specific header fields."""
    return load_vcf_frame(Path(path), ["GT"])[1]


def read_genotypes(vcf_path: Path | str) -> pl.LazyFrame:
    """Read a raw VCF or normalized parquet, retaining gVCF semantics across filtering."""
    from just_prs.normalize import read_genotype_provenance

    path = Path(vcf_path)
    with start_action(action_type="vcf:read_genotypes", path=str(path)):
        if path.suffix == ".parquet":
            lf = pl.scan_parquet(path)
            cols = lf.collect_schema().names()
            if "pos" not in cols and "start" in cols:
                lf = lf.rename({"start": "pos"})
            provenance = read_genotype_provenance(path)
        else:
            lf, provenance = load_vcf_frame(path, ["GT"], raw=True)
        if provenance.get("absence_means") == "blocks":
            return lf.with_columns(pl.lit(True).alias(BLOCKS_MARKER))
        if path.suffix == ".parquet" and provenance.get("absence_means"):
            return lf.with_columns(pl.lit(True).alias(VARIANT_ONLY_MARKER))
        return lf


def record_alleles_expr(ref_col: str = "ref", alt_col: str = "alt") -> pl.Expr:
    """``[REF, ALT1, ALT2, ...]`` for a VCF record, so a GT index selects its allele.

    polars-bio joins multi-allelic ALTs with ``|`` (``"G|T"``); VCF text and
    other producers use ``,``. Both are split, so allele index ``i`` of the GT
    string is ``list[i]``.
    """
    alts = (
        pl.col(alt_col).cast(pl.Utf8).fill_null("")
        .str.replace_all(",", "|", literal=True)
        .str.split("|")
    )
    return pl.concat_list([pl.col(ref_col).cast(pl.Utf8), alts])


def gt_allele_indices(gt_col: str = "GT") -> tuple[pl.Expr, pl.Expr]:
    """The allele indices of a GT string; the second is null for a haploid call.

    A haploid GT (``"1"``, written on male chrX/chrY and on chrM) is one allele,
    so it contributes one copy at most: a man has one X. A missing allele (``.``)
    or an unparseable index also gives ``None``; :func:`gt_no_call_expr` tells
    the two apart.
    """
    parts = pl.col(gt_col).cast(pl.Utf8).str.replace_all("|", "/", literal=True).str.split_exact("/", 1)
    first = parts.struct.field("field_0").cast(pl.Int64, strict=False)
    second = parts.struct.field("field_1").cast(pl.Int64, strict=False)
    return first, second


def gt_is_haploid_expr(gt_col: str = "GT") -> pl.Expr:
    """True for a one-allele GT (no ``/`` or ``|`` separator)."""
    return ~pl.col(gt_col).cast(pl.Utf8).str.contains(r"[/|]")


def gt_no_call_expr(gt_col: str = "GT") -> pl.Expr:
    """True for a missing GT, ``.``/``./.``, a half call (``./1``) or a bad index."""
    first, second = gt_allele_indices(gt_col)
    return (
        pl.col(gt_col).is_null()
        | first.is_null()
        | (second.is_null() & ~gt_is_haploid_expr(gt_col))
    )


def _called_alts_expr(alt_col: str) -> pl.Expr:
    """ALT alleles that are real sequence: no ``<NON_REF>``-style symbols, ``*`` or ``.``."""
    element = pl.element()
    return (
        pl.col(alt_col).cast(pl.Utf8).fill_null("")
        .str.replace_all(",", "|", literal=True)
        .str.split("|")
        .list.eval(
            element.filter(
                (element != "") & (element != ".") & (element != "*") & ~element.str.starts_with("<")
            )
        )
    )


def record_is_snv_expr(ref_col: str = "ref", alt_col: str = "alt") -> pl.Expr:
    """True when REF is one base and the record carries an SNV allele.

    A multi-allelic record mixing an SNV and an indel ALT (``REF=G, ALT=A|AA``)
    qualifies: the SNV allele is counted and the indel allele, compared as a
    string, never equals a single-base effect allele. A pure insertion
    (``REF=A, ALT=AT``) does not. A gVCF reference block (``ALT=<NON_REF>``)
    has no sequence ALT and qualifies, so its hom-ref call still scores.
    """
    alts = _called_alts_expr(alt_col)
    return (pl.col(ref_col).cast(pl.Utf8).str.len_chars() == 1) & (
        (alts.list.len() == 0) | alts.list.eval(pl.element().str.len_chars() == 1).list.any()
    )


def other_alleles_expr(
    candidates_col: str = "other_candidates", effect_allele_col: str = "effect_allele"
) -> pl.Expr:
    """The ``/``-separated other-allele candidates as a list, without the effect allele."""
    return (
        pl.col(candidates_col).cast(pl.Utf8).fill_null("").str.split("/")
        .list.set_difference(pl.concat_list([pl.col(effect_allele_col).cast(pl.Utf8), pl.lit("")]))
    )


def biallelic_snv_record_expr(ref_col: str = "ref", alt_col: str = "alt") -> pl.Expr:
    """One-base REF and one-character ALT: decided without splitting any list."""
    return (pl.col(ref_col).str.len_chars() == 1) & (pl.col(alt_col).str.len_chars() == 1)


def allele_compatible_expr(
    ref_col: str = "ref",
    alt_col: str = "alt",
    effect_allele_col: str = "effect_allele",
    other_candidates_col: str = "other_candidates",
    effect_is_snv_col: str = "effect_is_snv",
) -> pl.Expr:
    """Whether a VCF record describes the same variant as a scoring row.

    Position alone is not identity: an indel shares its anchor base with any SNV
    at that position, so a position-only join counts an SNV allele against an
    indel allele string.

    * An SNV row (single-base effect allele and other alleles) is scored only
      from a record with a one-base REF and an SNV allele (``record_is_snv_expr``).
      Its dose is the count of the effect base, so a third allele (scoring
      ``T/C``, sample ``T/G``) still counts the REF copy.
    * An indel row needs its effect allele among the record's alleles and, when
      an other allele is known (``other_allele`` or ``hm_inferOtherAllele``), one
      of those too. A record with fewer than two distinct alleles (a consumer
      array's homozygous ``ref=alt`` encoding) skips the other-allele check.

    * An array's unreadable marker (``ref=alt="."``) names no allele, so it is any
      row's: that place was tested and not read.

    The row-side columns come from ``prs._normalize_scoring_columns``. This
    splits lists, so engines apply it only to rows that
    :func:`biallelic_snv_record_expr` does not already decide.
    """
    alleles = record_alleles_expr(ref_col, alt_col)
    others = other_alleles_expr(other_candidates_col, effect_allele_col)
    no_other = others.list.len().fill_null(0) == 0
    other_present = others.list.set_intersection(alleles).list.len() > 0
    monomorphic = alleles.list.unique().list.len() < 2
    indel_ok = alleles.list.contains(pl.col(effect_allele_col)) & (no_other | monomorphic | other_present)
    return (
        pl.when((pl.col(ref_col) == ".") & (pl.col(alt_col) == ".")).then(pl.lit(True))
        .when(pl.col(effect_is_snv_col))
        .then(record_is_snv_expr(ref_col, alt_col))
        .otherwise(indel_ok)
        .fill_null(False)
    )


def biallelic_dosage_expr(
    gt_col: str = "GT",
    ref_col: str = "ref",
    alt_col: str = "alt",
    effect_allele_col: str = "effect_allele",
) -> pl.Expr:
    """:func:`compute_dosage_expr` for a record with one ALT, without list operations.

    Only valid where ALT holds a single allele; a multi-allelic record needs
    :func:`compute_dosage_expr`. The GT is parsed once here.
    """
    first, second = gt_allele_indices(gt_col)
    effect = pl.col(effect_allele_col)
    effect_is_ref = pl.col(ref_col) == effect
    effect_is_alt = pl.col(alt_col) == effect

    def copies(index: pl.Expr) -> pl.Expr:
        return (
            ((index == 0) & effect_is_ref).cast(pl.Int64) + ((index == 1) & effect_is_alt).cast(pl.Int64)
        ).fill_null(0)

    return (
        pl.when(gt_no_call_expr(gt_col))
        .then(pl.lit(0, dtype=pl.Int64))
        .otherwise(copies(first) + copies(second))
        .cast(pl.Int64)
        .alias("dosage")
    )


def compute_dosage_expr(
    gt_col: str = "GT",
    ref_col: str = "ref",
    alt_col: str = "alt",
    effect_allele_col: str = "effect_allele",
) -> pl.Expr:
    """Build a Polars expression that counts the effect allele in a GT string.

    Each GT index selects an allele from ``[REF, ALT1, ALT2, ...]`` (multi-allelic
    ALTs are split, see :func:`record_alleles_expr`), and the dosage is the number
    of selected alleles equal to the effect allele. A haploid GT has one allele,
    so it gives 0 or 1 (see :func:`gt_allele_indices`). A no-call gives 0; callers that need to tell a
    no-call from a true 0 use :func:`gt_no_call_expr`.

    This compares allele strings only. Whether the record is the scoring row's
    variant at all is :func:`allele_compatible_expr`'s job.

    Args:
        gt_col: Name of the GT column
        ref_col: Name of the ref allele column
        alt_col: Name of the alt allele column
        effect_allele_col: Name of the effect allele column

    Returns:
        Polars expression computing dosage as Int64
    """
    first, second = gt_allele_indices(gt_col)
    alleles = record_alleles_expr(ref_col, alt_col)
    effect = pl.col(effect_allele_col)
    allele_1 = alleles.list.get(first, null_on_oob=True)
    allele_2 = alleles.list.get(second, null_on_oob=True)
    dosage = (allele_1 == effect).cast(pl.Int64).fill_null(0) + (allele_2 == effect).cast(pl.Int64).fill_null(0)
    return (
        pl.when(gt_no_call_expr(gt_col))
        .then(pl.lit(0))
        .otherwise(dosage)
        .cast(pl.Int64)
        .alias("dosage")
    )
