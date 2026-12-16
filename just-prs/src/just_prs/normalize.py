"""VCF normalization: read, normalize columns, compute genotype, apply quality filters, sink to Parquet."""

from pathlib import Path

import polars as pl
from eliot import start_action
from pydantic import BaseModel, Field

from just_prs.karyotype import Karyotype, infer_karyotype
from just_prs.vcf import load_vcf_frame


class VcfFilterConfig(BaseModel):
    """Configurable quality filters for VCF normalization.

    All fields are optional. When ``None`` the corresponding filter is skipped.
    Can be loaded from YAML via ``VcfFilterConfig.model_validate(yaml.safe_load(...))``.
    """

    pass_filters: list[str] | None = Field(
        default=None,
        description='Keep rows where FILTER is in this list (e.g. ["PASS", "."]).',
    )
    min_depth: int | None = Field(
        default=None, description="Keep rows where FORMAT/DP >= this value when the field is declared."
    )
    min_qual: float | None = Field(
        default=None, description="Keep rows where QUAL >= this value."
    )
    sex: str | None = Field(
        default=None,
        description='Sample sex ("Male" / "Female"). When Female, a warning is logged if chrY variants exist.',
    )


_DEFAULT_FORMAT_FIELDS: list[str] = ["GT", "DP"]


def _find_column_ci(schema_names: list[str], target: str) -> str | None:
    """Case-insensitive column lookup. Returns the actual column name or ``None``."""
    target_lower = target.lower()
    for name in schema_names:
        if name.lower() == target_lower:
            return name
    return None


def _expand_pass_filters(pass_filters: list[str]) -> list[str]:
    """Expand the FILTER allow-list to cover the VCF "missing" sentinel.

    The VCF spec uses ``.`` for an unfiltered/missing FILTER. Our normalized
    frame stores that value as an empty string ``""``. So a config of ``["PASS", "."]``
    would never match GATK HaplotypeCaller-style records (FILTER=".") and would
    drop every row. Treat ``.`` and ``""`` as the same "no filter applied" value.
    """
    allowed = set(pass_filters)
    if "." in allowed or "" in allowed:
        allowed.update({".", ""})
    return list(allowed)


def normalize_vcf(
    vcf_path: Path,
    output_path: Path,
    config: VcfFilterConfig | None = None,
    format_fields: list[str] | None = None,
) -> Path:
    """Read a VCF, normalize columns, apply quality filters, and write Parquet.

    Args:
        vcf_path: Path to ``.vcf`` or ``.vcf.gz`` file.
        output_path: Destination Parquet path (written with zstd compression).
        config: Optional quality filter settings. ``None`` means no filtering.
        format_fields: FORMAT fields to include (default ``["GT", "DP"]``).

    Returns:
        The *output_path* for convenience.
    """
    if config is None:
        config = VcfFilterConfig()

    if format_fields is None:
        format_fields = list(_DEFAULT_FORMAT_FIELDS)
    if "GT" not in format_fields:
        format_fields = ["GT", *format_fields]

    with start_action(
        action_type="vcf:normalize",
        vcf_path=str(vcf_path),
        output_path=str(output_path),
        format_fields=format_fields,
    ) as action:
        lf, provenance = load_vcf_frame(vcf_path, format_fields)
        df = lf.collect()
        provenance = _genotype_provenance(provenance, df)

        # --- quality filters (applied on the materialized DataFrame) ---
        if config.pass_filters is not None:
            if "filter" in df.columns:
                df = df.filter(pl.col("filter").is_in(_expand_pass_filters(config.pass_filters)))

        if config.min_depth is not None:
            dp_col = _find_column_ci(df.columns, "DP")
            if dp_col is not None:
                df = df.filter(pl.col(dp_col).cast(pl.Int64, strict=False) >= config.min_depth)

        if config.min_qual is not None:
            q_col = _find_column_ci(df.columns, "qual")
            if q_col is not None:
                df = df.filter(pl.col(q_col).cast(pl.Float64, strict=False) >= config.min_qual)

        # --- chrY warning for females ---
        if config.sex is not None and config.sex.lower() == "female":
            chr_y_count = df.filter(pl.col("chrom") == "Y").height
            if chr_y_count > 0:
                action.log(
                    message_type="vcf:chrY_warning_female",
                    chr_y_variants=chr_y_count,
                    note="chrY variants found for a female sample. They are kept but may indicate sample mix-up.",
                )

        karyotype = infer_karyotype(df.lazy(), provenance.get("genome_build", "GRCh38"))
        provenance["karyotype"] = karyotype.karyotype.value
        provenance["karyotype_evidence"] = karyotype.model_dump_json()
        declared = provenance.get("declared_karyotype")
        if declared and karyotype.karyotype != Karyotype.UNKNOWN and declared != karyotype.karyotype.value:
            action.log(
                message_type="vcf:karyotype_disagrees_with_caller",
                declared=declared,
                inferred=karyotype.karyotype.value,
            )
        if config.sex is not None and karyotype.x_copies is not None:
            expected = {"female": 2, "male": 1}.get(config.sex.lower())
            if expected is not None and expected != karyotype.x_copies:
                action.log(
                    message_type="vcf:karyotype_disagrees_with_sex",
                    sex=config.sex,
                    inferred=karyotype.karyotype.value,
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(
            output_path,
            compression="zstd",
            metadata={f"{PROVENANCE_PREFIX}{key}": value for key, value in provenance.items()},
        )

        action.log(
            message_type="vcf:normalize_complete",
            rows=df.height,
            columns=df.columns,
            output_path=str(output_path),
            caller=provenance.get("caller"),
            caller_version=provenance.get("caller_version"),
            ploidy_model=provenance.get("ploidy_model"),
            karyotype=provenance.get("karyotype"),
        )

        return output_path


PROVENANCE_PREFIX = "just_prs."
NORMALIZATION_VERSION = "3"


def normalized_cache_is_current(output: Path, source: Path) -> bool:
    """Reject stale, unreadable and pre-just-vcf normalizations."""
    if not output.is_file() or output.stat().st_mtime_ns < source.stat().st_mtime_ns:
        return False
    try:
        return read_genotype_provenance(output).get("normalization_version") == NORMALIZATION_VERSION
    except (OSError, pl.exceptions.PolarsError):
        return False


def _genotype_provenance(provenance: dict[str, str], df: pl.DataFrame) -> dict[str, str]:
    """Header provenance plus the caller's ploidy model, read from the unfiltered calls.

    ``ploidy_model`` is ``sex_aware`` when the caller wrote a haploid X/Y GT,
    filtered a call as ``PloidyConflict`` or declared a karyotype; otherwise
    ``diploid`` (every X/Y call written with two alleles, as DeepVariant 1.1.0
    does for a man).
    """
    provenance["normalization_version"] = NORMALIZATION_VERSION
    sex_contigs = df.filter(pl.col("chrom").is_in(["X", "Y"]))
    haploid_calls = sex_contigs.filter(
        pl.col("GT").is_not_null() & ~pl.col("GT").str.contains(r"[/|]") & (pl.col("GT") != ".")
    ).height
    ploidy_conflicts = (
        sex_contigs.filter(pl.col("filter").str.contains("PloidyConflict")).height
        if "filter" in df.columns
        else 0
    )
    sex_aware = haploid_calls > 0 or ploidy_conflicts > 0 or "declared_karyotype" in provenance
    provenance["ploidy_model"] = "sex_aware" if sex_aware else "diploid"
    provenance["normalized_by"] = f"just-prs {_package_version()}"
    return provenance


def _package_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("just-prs")
    except PackageNotFoundError:
        return "unknown"


def read_genotype_provenance(parquet_path: Path | str) -> dict[str, str]:
    """The provenance :func:`normalize_vcf` stored in a normalized parquet.

    Keys (when known): ``caller``, ``caller_version``, ``vcf_format``,
    ``declared_karyotype``, ``genome_build``, ``ploidy_model``, ``karyotype``,
    ``karyotype_evidence`` (JSON), ``normalized_by``, ``absence_means`` and
    ``normalization_version``. Empty for a parquet
    written by something else.
    """
    metadata = pl.read_parquet_metadata(parquet_path)
    return {
        key.removeprefix(PROVENANCE_PREFIX): value
        for key, value in metadata.items()
        if key.startswith(PROVENANCE_PREFIX)
    }
