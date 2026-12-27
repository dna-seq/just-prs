"""What goes to ``just-dna-seq/prs-percentiles`` beside the reference curves (#17).

The curves alone cannot be reproduced: they do not say which scoring file, which rows or
which code produced them. Each published PGS ID therefore ships its matched-row manifest
(``reference_scores/{panel}/{pgs_id}/matched_rows.parquet``, written by
``compute_reference_prs_polars``) **byte for byte**, so its SHA-256 equals the
``matched_rows_sha256`` its ``{panel}_quality.parquet`` row carries, plus one index of
them and a dataset card that says how to check a local scoring file.

``collect_matched_rows`` refuses rather than warns: a curve published without its
manifest, or beside a manifest that is not the one it was computed with, is the
unreproducible state #17 exists to end.
"""

from collections.abc import Callable, Iterable
from pathlib import Path

import polars as pl

from just_prs.io_utils import sha256_file
from just_prs.reference import MATCHED_ROWS_FILENAME, MATCHED_ROWS_VERSION, REFERENCE_SCORES_VERSION

#: Columns of ``data/{panel}_matched_rows_index.parquet``.
MATCHED_ROWS_INDEX_COLUMNS: dict[str, pl.DataType] = {
    "pgs_id": pl.Utf8,
    "path_in_repo": pl.Utf8,
    "matched_rows_version": pl.Int32,
    "sha256": pl.Utf8,
    "bytes": pl.Int64,
    "n_rows": pl.Int64,
    # #23: whether the manifest's rows sum to the file's own score ('exact') or an
    # additive approximation of it ('approximated'), from the quality row.
    "formula_status": pl.Utf8,
    "formula_flags": pl.Utf8,
    "formula_unsupported_terms": pl.Int64,
    # Rows computed as dominant / recessive (min(d, 1) / max(d - 1, 0) of the row's
    # assembled dose) rather than summed: weight x dose of their records does not apply.
    "formula_terms_modelled": pl.Int32,
}


class MatchedRowsError(RuntimeError):
    """A published curve's matched-row manifest is missing, stale or not the one it was computed with."""


def matched_rows_repo_path(panel: str, pgs_id: str) -> str:
    """Where a score's manifest lives in the percentiles repo.

    One folder per thousand IDs (``PGS000``: PGS000000 to PGS000999): HF advises under
    10,000 files a folder, the catalog holds 7,000 scores and grows, and the path is
    written into the published index, so splitting later would mean uploading it all again.
    """
    return f"data/matched_rows/{panel}/{pgs_id[:6]}/{pgs_id}.parquet"


def matched_rows_index_filename(panel: str) -> str:
    return f"{panel}_matched_rows_index.parquet"


def collect_matched_rows(
    cache_dir: Path,
    panel: str,
    quality_df: pl.DataFrame,
    pgs_ids: Iterable[str],
    *,
    log: Callable[[str], None] | None = None,
    progress_every: int = 500,
) -> pl.DataFrame:
    """Index the manifests of ``pgs_ids``, checking each against its quality row.

    Returns ``MATCHED_ROWS_INDEX_COLUMNS`` plus ``local_path``, one row per ID, sorted.
    Raises ``MatchedRowsError`` naming every ID whose quality row lacks a manifest
    checksum or holds an older ``matched_rows_version``, whose file is missing, or whose
    file hashes to anything but that checksum. Row counts come from the parquet footer;
    no manifest is loaded.
    """
    wanted = sorted(set(pgs_ids))
    needed = {"pgs_id", "matched_rows_version", "matched_rows_sha256"}
    missing_columns = needed - set(quality_df.columns)
    if missing_columns:
        raise MatchedRowsError(
            f"{panel}_quality.parquet has no {sorted(missing_columns)}: its scores predate #17; "
            f"rescore them (REFERENCE_SCORES_VERSION {REFERENCE_SCORES_VERSION})."
        )
    quality = {
        row["pgs_id"]: row
        for row in quality_df.select(
            sorted(needed) + [
                c for c in ("formula_status", "formula_flags", "formula_unsupported_terms", "formula_terms_modelled")
                if c in quality_df.columns
            ]
        ).unique("pgs_id", keep="last").iter_rows(named=True)
    }
    scores_dir = cache_dir / "reference_scores" / panel
    problems: list[str] = []
    rows: list[dict[str, object]] = []
    for done, pgs_id in enumerate(wanted, start=1):
        row = quality.get(pgs_id)
        path = scores_dir / pgs_id / MATCHED_ROWS_FILENAME
        if row is None or row["matched_rows_sha256"] is None:
            problems.append(f"{pgs_id}: no manifest checksum in the quality report")
        elif row["matched_rows_version"] is None or row["matched_rows_version"] < MATCHED_ROWS_VERSION:
            problems.append(f"{pgs_id}: manifest version {row['matched_rows_version']} < {MATCHED_ROWS_VERSION}")
        elif not path.is_file():
            problems.append(f"{pgs_id}: {path} missing")
        else:
            digest = sha256_file(path)
            if digest != row["matched_rows_sha256"]:
                problems.append(f"{pgs_id}: {path.name} hashes {digest[:12]}, quality row says {row['matched_rows_sha256'][:12]}")
            else:
                rows.append({
                    "pgs_id": pgs_id,
                    "path_in_repo": matched_rows_repo_path(panel, pgs_id),
                    "matched_rows_version": int(row["matched_rows_version"]),
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                    "n_rows": pl.scan_parquet(path).select(pl.len()).collect().item(),
                    "formula_status": row.get("formula_status"),
                    "formula_flags": row.get("formula_flags"),
                    "formula_unsupported_terms": row.get("formula_unsupported_terms"),
                    "formula_terms_modelled": row.get("formula_terms_modelled"),
                    "local_path": str(path),
                })
        if log is not None and (done % progress_every == 0 or done == len(wanted)):
            log(f"Matched-row manifests {panel}: {done}/{len(wanted)} checked, {len(problems)} refused")
    if problems:
        shown = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise MatchedRowsError(
            f"{len(problems)} of {len(wanted)} published {panel} curves have no current matched-row "
            f"manifest; nothing was uploaded:\n  {shown}{more}"
        )
    schema = {**MATCHED_ROWS_INDEX_COLUMNS, "local_path": pl.Utf8}
    return pl.DataFrame(rows, schema=schema).sort("pgs_id")


def provenance_coverage(quality_df: pl.DataFrame, pgs_ids: Iterable[str]) -> dict[str, int]:
    """How many published scores a reader cannot trace to a scoring file or a commit.

    ``no_source_sha256``: no download was recorded (a parquet from a mirror or parsed before
    #17), so ``scoring_source_sha256`` is null; ``no_commit``: null ``just_prs_commit`` (a wheel);
    ``dirty_commit``: computed from a checkout with uncommitted changes.
    """
    wanted = quality_df.filter(pl.col("pgs_id").is_in(sorted(set(pgs_ids)))).unique("pgs_id", keep="last")

    def count(expr: pl.Expr) -> int:
        return wanted.filter(expr).height

    commit = pl.col("just_prs_commit") if "just_prs_commit" in wanted.columns else pl.lit(None, dtype=pl.Utf8)
    source = pl.col("scoring_source_sha256") if "scoring_source_sha256" in wanted.columns else pl.lit(None, dtype=pl.Utf8)
    return {
        "n_published": wanted.height,
        "no_source_sha256": count(source.is_null()),
        "no_commit": count(commit.is_null()),
        "dirty_commit": count(commit.str.ends_with("-dirty").fill_null(False)),
    }


def published_matched_rows_index(index: pl.DataFrame) -> pl.DataFrame:
    """The index as published: no local paths."""
    return index.select(list(MATCHED_ROWS_INDEX_COLUMNS))


def reference_commit_message(panel: str, index: pl.DataFrame, generator: tuple[str | None, str | None]) -> str:
    """Commit message of the curves' publish: names both versions and the generator (#17 item 3)."""
    version, commit = generator
    return (
        f"Reference curves {panel}: REFERENCE_SCORES_VERSION {REFERENCE_SCORES_VERSION}, "
        f"matched-row manifests version {MATCHED_ROWS_VERSION} ({index.height} scores), "
        f"just-prs {version or 'unknown'} commit {commit or 'unknown'}"
    )


def reference_percentiles_card(panel: str, index: pl.DataFrame, generator: tuple[str | None, str | None]) -> str:
    """The dataset card of ``just-dna-seq/prs-percentiles``: what each file is and how to check one."""
    version, commit = generator
    total_bytes = int(index["bytes"].sum()) if index.height else 0
    return f"""---
license: mit
---

# PRS reference distributions

Polygenic score distributions of the 1000 Genomes reference panel, one per
[PGS Catalog](https://www.pgscatalog.org/) score and superpopulation, computed by
[just-prs](https://github.com/dna-seq/just-prs) from the harmonized GRCh38 scoring files.

Last published for panel `{panel}`: {index.height} scores, `REFERENCE_SCORES_VERSION`
{REFERENCE_SCORES_VERSION}, matched-row manifests version {MATCHED_ROWS_VERSION}, just-prs
{version or 'unknown'} at commit `{commit or 'unknown'}`. The commit that published them
names the same versions.

## Files

| Path | What it holds |
|---|---|
| `data/{{panel}}_distributions.parquet` | One row per score and superpopulation: mean, SD, quantiles, with catalog metadata |
| `data/{{panel}}_distributions_by_sex.parquet` | The same per sex and X-chromosome coding, for scores with non-PAR X or Y rows |
| `data/{{panel}}_quality.parquet` | One row per score: match counts, status, and where the curve came from (below) |
| `data/{{panel}}_distribution_quality_issues.parquet`, `data/{{panel}}_distribution_audit_summary.json` | Audit of the curves; a score with an `ERROR` issue is withheld |
| `data/{{panel}}_matched_rows_index.parquet` | One row per published score: `path_in_repo`, `sha256`, `bytes`, `n_rows` of its manifest |
| `data/matched_rows/{{panel}}/{{pgs_id[:6]}}/{{pgs_id}}.parquet` | The matched-row manifest of one score (`PGS003429` under `PGS003/`) ({total_bytes / 1e9:.1f} GB for `{panel}` in all) |

## Where a curve came from

Each row of `data/{{panel}}_quality.parquet` names:

- `scoring_source_sha256`: SHA-256 of the harmonized scoring file **as downloaded from the
  PGS Catalog**, the `.txt.gz` itself (not its decompressed text), with `scoring_source_url`.
  Null where no download was recorded (a file taken from a mirror).
- `scoring_file_sha256`: SHA-256 of the parquet just-prs parsed that file into.
- `just_prs_version`, `just_prs_commit`, `scores_version` (`REFERENCE_SCORES_VERSION`).
- `matched_rows_version` and `matched_rows_sha256`: the manifest, byte for byte as published here.
- `formula_status`: `exact` when the curve is the scoring file's own formula, `approximated`
  when the file defines another one (interaction, haplotype or diplotype rows, a row marked
  both dominant and recessive, `formula_flags` naming which, or ratio-scale weights) and the
  curve is the additive sum of its weights, with `formula_unsupported_terms` the rows not
  computed as the file defines them. Null where the scoring file was not at hand. A curve
  marked `approximated` is not the original score's distribution. Dominant and recessive rows
  are computed as PLINK2 `--score` computes them, `min(dose, 1)` and `max(dose - 1, 0)` on the
  row's assembled dose (diploid sites only; off them such a row adds nothing), and counted in
  `formula_terms_modelled`; the manifest's `scoring_row` joins each to the file's `is_dominant`
  / `is_recessive` column. A curve with such rows and a null `formula_terms_modelled` was
  summed additively and is marked `approximated`.

To check that a scoring file you hold is the one a curve was computed from:

```bash
sha256sum PGS003429_hmPOS_GRCh38.txt.gz
```

```python
import polars as pl
q = pl.read_parquet("hf://datasets/just-dna-seq/prs-percentiles/data/{panel}_quality.parquet")
q.filter(pl.col("pgs_id") == "PGS003429").select("scoring_source_sha256", "scoring_source_url")
```

The two hashes are equal for the same file. The PGS Catalog republishes a harmonized
file when it re-harmonizes, so a different hash means a different file, not a corrupt one.

## The matched-row manifest

One row per panel record a score read. `scoring_row` (0-based data row of the scoring file),
`hm_chr`, `hm_pos`, `effect_allele`, `other_allele` are the file's row **as the file gives it**;
`strand_flipped` says the row was matched as its complement. `panel_chrom`, `panel_ref`,
`panel_alt` and `panel_id` are the panel record; `panel_id` is null where it is
`{{panel_chrom}}:{{hm_pos}}:{{panel_ref}}:{{panel_alt}}`. `effect_is_alt` says whether the
effect allele is that record's ALT. `effect_weight` (or `dosage_*_weight`) is the weight applied.
`role` is `scored` for the row's own record (these rows number `variants_matched`) or
`other_alt_subtracted` for another ALT at a split site whose REF is the effect allele, its
weight negated. A sample's score is the sum over the manifest of weight times the effect-allele
dose read from the named record (`ALT` copies, or 2 minus them when `effect_is_alt` is false),
with a man's non-PAR X and Y read once in `score_copies`.
"""
