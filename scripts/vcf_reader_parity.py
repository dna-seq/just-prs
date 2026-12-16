"""Compare the polars-bio VCF reader with just-vcf's on one public genome, row for row.

Keep old.parquet from the environment that published our scores. Run new and ours here:

    uv run python scripts/vcf_reader_parity.py new VCF OUT_DIR     # just_vcf.load in the same frame
    uv run python scripts/vcf_reader_parity.py ours VCF OUT_DIR    # normalize_vcf
    uv run python scripts/vcf_reader_parity.py compare OUT_DIR     # counts only, no rows

Both use the published profile's filter (FILTER in PASS or "."). `genotype_sha256_v1` hashes chrom, pos,
ref, alt and genotype, so equal multisets of those five columns keep every precomputed lookup valid.
"""

import json
import os
import sys
import time
from pathlib import Path

import polars as pl

KEY = ["chrom", "pos", "ref", "alt", "gt_token"]


def write_ours(vcf: Path, out: Path) -> None:
    from just_prs.normalize import VcfFilterConfig, normalize_vcf, read_genotype_provenance

    normalize_vcf(vcf, out / "ours.parquet", VcfFilterConfig(pass_filters=["PASS", "."]))
    (out / "ours.json").write_text(json.dumps(read_genotype_provenance(out / "ours.parquet"), indent=1))


def write_new(vcf: Path, out: Path) -> None:
    os.environ.setdefault("JUST_VCF_CACHE_DIR", str(out / "just-vcf"))
    import just_vcf

    loaded = just_vcf.load(vcf)
    calls = loaded.calls
    facet = loaded.facets.collect().to_dicts()[0]
    facts = {
        "facet": {k: v for k, v in facet.items() if v is not None},
        "warnings": list(loaded.warnings),
        "blocks": loaded.blocks.select(pl.len()).collect().item(),
        "split_rows": calls.filter(pl.col("split_signal").is_not_null()).select(pl.len()).collect().item(),
    }
    frame = calls.select(
        pl.col("chrom"),
        pl.col("pos").cast(pl.Int64),
        pl.col("end_pos").cast(pl.Int64).alias("end"),
        pl.col("ids").list.join(";").fill_null("").alias("rsid"),
        pl.col("source_ref").alias("ref"),
        pl.col("alts").list.join("|").alias("alt"),
        pl.col("qual").cast(pl.Float64),
        pl.col("filters").list.join(";").fill_null("").alias("filter"),
        pl.col("source_gt").alias("GT"),
        pl.col("dp").cast(pl.Int64).alias("DP"),
        pl.col("gt_alleles").list.sort().alias("genotype"),
    ).filter(pl.col("filter").is_in(["PASS", ".", ""]))
    frame.sink_parquet(out / "new.parquet", compression="zstd")
    (out / "new.json").write_text(json.dumps(facts, indent=1, default=str))


def _tokens(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(path).with_columns(
        pl.col("chrom").replace({"M": "MT"}),
        pl.col("genotype").list.drop_nulls().list.sort().list.join("/").replace("", ".").fill_null(".").alias("gt_token"),
    )


def compare(out: Path) -> None:
    candidate = "ours" if (out / "ours.parquet").exists() else "new"
    old, new = _tokens(out / "old.parquet"), _tokens(out / f"{candidate}.parquet")
    counts = {"candidate": candidate}
    for name, frame in (("old", old), ("new", new)):
        counts[name] = frame.select(pl.len()).collect().item()
    tally = [f.group_by(KEY).agg(pl.len().alias(n)) for f, n in ((old, "n_old"), (new, "n_new"))]
    both = tally[0].join(tally[1], on=KEY, how="full", coalesce=True, nulls_equal=True).collect()
    differ = both.filter(pl.col("n_old").fill_null(0) != pl.col("n_new").fill_null(0))
    counts["keys_that_differ"] = differ.height
    counts["only_old"] = differ["n_new"].is_null().sum()
    counts["only_new"] = differ["n_old"].is_null().sum()
    counts["differ_by_chrom"] = dict(differ.group_by("chrom").len().sort("len", descending=True).head(12).iter_rows())
    site = ["chrom", "pos"]
    ref_key = ["chrom", "pos", "ref", "alt"]
    joined = old.unique(ref_key, keep="none").join(new.unique(ref_key, keep="none"), on=ref_key, suffix="_new")
    columns = ("GT", "DP", "qual", "rsid", "filter", "end", "gt_token")
    counts.update(joined.select(
        pl.len().alias("shared_rows"),
        *(pl.col(col).ne_missing(pl.col(f"{col}_new")).sum().alias(f"{col}_differs") for col in columns),
    ).collect().row(0, named=True))
    counts["sites_only_old"] = old.select(site).unique().join(new.select(site).unique(), on=site, how="anti").select(pl.len()).collect().item()
    print(json.dumps(counts, indent=1))
    (out / "compare.json").write_text(json.dumps(counts, indent=1))


if __name__ == "__main__":
    step, args = sys.argv[1], [Path(a) for a in sys.argv[2:]]
    args[-1].mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    {"ours": write_ours, "new": write_new, "compare": compare}[step](*args)
    print(step, round(time.perf_counter() - start, 1), "s")
