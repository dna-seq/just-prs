"""``prs module``: score a compiled just-dna-format module on one genome (after A5).

The command owns what :func:`just_prs.module_reader.score_module` leaves to its caller:
the genome's normalization and build check, the callable set (only from a file the
caller names), the reference-allele universe and the published strand-flip table
(both pulled here, never inside the reader), and the sample's ancestry (only as
given). Design: ``docs/module-consumer-plan.md``, "CLI (after A5)".

Heavy imports (polars, the reader, the format) happen inside the command, so
importing the CLI stays cheap and fork-safe.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    import polars as pl

    from just_prs.module_reader import Module, ModuleModelResult

app = typer.Typer(
    name="module",
    help="Score compiled just-dna-format modules (strict contract: missing stays missing).",
    no_args_is_help=True,
)
console = Console()

SCORING_BUILD = "GRCh38"


def normalized_genome(source: Path, cache_dir: Path) -> Path:
    """A normalized genotypes parquet for ``source``: itself when it is one, else a cached normalization."""
    from just_prs.normalize import normalize_vcf, normalized_cache_is_current

    if source.suffix == ".parquet":
        return source
    tag = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:12]
    stem = source.name.removesuffix(".gz").removesuffix(".vcf")
    out_dir = cache_dir / "normalized" / "modules"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stem}-{tag}.parquet"
    if normalized_cache_is_current(out, source):
        return out
    return normalize_vcf(source, out)


def _norm_chrom(col: str) -> "pl.Expr":
    import polars as pl

    return pl.col(col).cast(pl.Utf8).str.replace(r"^(?i:chr)", "")


def callable_positions(path: Path, module: Module) -> "pl.DataFrame":
    """The module's placed ``(chrom, pos)`` positions that ``path`` proves callable.

    ``path`` is a BED of callable regions (0-based, half-open; ``.bed`` or ``.bed.gz``),
    or a table with ``chrom`` and ``pos`` columns (parquet, CSV, TSV; 1-based positions).
    Only positions a model of the module scores are kept.
    """
    import polars as pl

    placed = pl.DataFrame(
        sorted({(t.chrom, t.pos) for m in module.models.values() for t in m.terms if t.placed}),
        schema={"chrom": pl.Utf8, "pos": pl.Int64},
        orient="row",
    )
    name = path.name.lower()
    if name.endswith((".bed", ".bed.gz")):
        raw = pl.read_csv(path, separator="\t", has_header=False, comment_prefix="#", infer_schema=False)
        regions = raw.select(
            raw.columns[0], pl.col(raw.columns[1]).cast(pl.Int64), pl.col(raw.columns[2]).cast(pl.Int64)
        ).rename(dict(zip(raw.columns[:3], ["chrom", "start", "end"]))).with_columns(_norm_chrom("chrom"))
        hits = placed.join(regions, on="chrom", how="inner").filter(
            (pl.col("pos") > pl.col("start")) & (pl.col("pos") <= pl.col("end"))
        )
        return hits.select("chrom", "pos").unique().sort("chrom", "pos")
    if name.endswith(".parquet"):
        table = pl.read_parquet(path, columns=["chrom", "pos"])
    else:
        table = pl.read_csv(
            path, separator="\t" if name.endswith((".tsv", ".tsv.gz", ".txt")) else ",",
            columns=["chrom", "pos"], schema_overrides={"chrom": pl.Utf8, "pos": pl.Int64},
        )
    table = table.select(_norm_chrom("chrom").alias("chrom"), pl.col("pos").cast(pl.Int64))
    return placed.join(table, on=["chrom", "pos"], how="semi").sort("chrom", "pos")


def _universe(cache_dir: Path):
    """The GRCh38 reference-allele universe, pulled when missing; None when unavailable."""
    from just_prs.hf import needs_pull, pull_reference_allele_universe, reference_allele_universe_filename
    from just_prs.prs import prepare_reference_universe

    ref_dir = cache_dir / "reference"
    path = ref_dir / reference_allele_universe_filename(SCORING_BUILD)
    if needs_pull(path):
        try:
            pull_reference_allele_universe(ref_dir, genome_build=SCORING_BUILD)
        except Exception as exc:  # offline or not published: score without it
            console.print(f"[yellow]Reference-allele universe unavailable ({exc}).[/yellow]")
    if not path.exists():
        console.print(
            "[yellow]No reference-allele universe: a Catalog term absent from the genome stays missing "
            "even inside the callable set.[/yellow]"
        )
        return None
    return prepare_reference_universe(path, genome_build=SCORING_BUILD)


def _resolve_models(module: Module, requested: list[str] | None) -> list[str] | None:
    """Requested handles matched as the format compares them (``key_text``)."""
    if not requested:
        return None
    from just_dna_format.keys import key_text

    by_key = {key_text(handle): handle for handle in module.models}
    unknown = [r for r in requested if key_text(r) not in by_key]
    if unknown:
        console.print(
            f"[red]Module {module.name!r} has no models {unknown}; it has {sorted(module.models)}.[/red]"
        )
        raise typer.Exit(code=1)
    return [by_key[key_text(r)] for r in requested]


def _print_result(result: ModuleModelResult) -> None:
    table = Table(title=f"{result.result_id} ({result.link.value})", show_header=False)
    table.add_column("field", style="cyan")
    table.add_column("value")
    table.add_row("status", result.status.value)
    if result.bound_pgs_id:
        table.add_row("bound to", f"{result.bound_pgs_id} (catalog terms identical: {result.catalog_identical})")
    if result.prs_result is not None:
        table.add_row("score", f"{result.prs_result.score:.6g}")
    if result.weight_mass_coverage is not None:
        table.add_row("weight coverage", f"{result.weight_mass_coverage:.1%} (floor {result.weight_coverage_floor:.0%})")
    if result.prediction is not None and result.prediction.probabilities is not None:
        for cls, p in result.prediction.probabilities.items():
            table.add_row(f"P({cls})", f"{p:.4f}")
    if result.missing_terms:
        shown = ", ".join(f"{k}:{a}" for k, a in result.missing_terms[:8])
        more = f" (+{len(result.missing_terms) - 8} more)" if len(result.missing_terms) > 8 else ""
        table.add_row("missing terms", f"{len(result.missing_terms)}: {shown}{more}")
    for ref in result.references:
        pct = ref.percentile
        if pct.percentile is not None:
            where = f"percentile {pct.percentile:.1f}"
        elif pct.percentile_lower is not None:
            where = f"percentile between {pct.percentile_lower:g} and {pct.percentile_upper:g}"
        else:
            where = "withheld"
        z = f", z {pct.z_score:.2f}" if pct.z_score is not None else ""
        table.add_row(f"{ref.ancestry} {ref.cohort or ''} ({ref.basis})".replace("  ", " "), where + z)
    console.print(table)


@app.command("score")
def score(
    module_dir: Annotated[Path, typer.Argument(help="A compiled module directory (parquet tables + manifest.json)")],
    vcf: Annotated[str, typer.Option("--vcf", "-v", help="VCF, alias (e.g. 'anton') or normalized genotypes parquet")],
    callable_file: Annotated[
        Optional[Path],
        typer.Option(
            "--callable-positions",
            help=(
                "Evidence of callability: a BED of callable regions, or a table with chrom and pos. "
                "Inside it an absent locus of a variant-only VCF is hom-ref; without it only present "
                "calls count. Never assumed."
            ),
        ),
    ] = None,
    ancestry: Annotated[
        Optional[str],
        typer.Option("--ancestry", help="The sample's superpopulation (e.g. EUR); none: no reference is placed"),
    ] = None,
    model: Annotated[
        Optional[list[str]], typer.Option("--model", "-m", help="Model handle to score (repeatable); default all")
    ] = None,
    strand_flips: Annotated[
        bool,
        typer.Option("--strand-flips/--no-strand-flips", help="Use the published strand-flip table for bound models"),
    ] = True,
    reference_universe: Annotated[
        bool,
        typer.Option(
            "--reference-universe/--no-reference-universe",
            help="With --callable-positions: take a Catalog term's REF from the reference-allele universe",
        ),
    ] = True,
    output: Annotated[Optional[Path], typer.Option("--output", "-o", help="Write the results as JSON")] = None,
    cache_dir: Annotated[
        Optional[Path], typer.Option("--cache-dir", help="Cache root (default: PRS_CACHE_DIR or the user cache)")
    ] = None,
) -> None:
    """Score a compiled module on one genome under the strict contract.

    A missing genotype stays missing; an identity model below its weight-coverage floor
    gets no score; a multinomial model needs every term. Results are keyed
    ``module:<module>/<model>``, never by a PGS ID.
    """
    from just_prs.cli import _resolve_vcf
    from just_prs.module_reader import ModuleError, read_module, score_module
    from just_prs.scoring import resolve_cache_dir
    from just_prs.vcf import detect_genome_build

    root = cache_dir or resolve_cache_dir()
    source = _resolve_vcf(vcf, root)
    if not (module_dir / "manifest.json").is_file():
        console.print(f"[red]{module_dir} holds no manifest.json: not a compiled module directory.[/red]")
        raise typer.Exit(code=1)
    try:
        module = read_module(module_dir)
    except ModuleError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    models = _resolve_models(module, model)

    build = detect_genome_build(source)
    if build is not None and build != SCORING_BUILD:
        console.print(
            f"[red]{source} is {build}; modules are scored on {SCORING_BUILD}. Lift the sample first.[/red]"
        )
        raise typer.Exit(code=1)
    genotypes = normalized_genome(source, root)

    positions = None
    universe = None
    if callable_file is not None:
        positions = callable_positions(callable_file, module)
        console.print(f"Callable: {positions.height} of the module's placed positions ({callable_file}).")
        if reference_universe:
            universe = _universe(root)
    flips = None
    if strand_flips:
        from just_prs.prs_catalog import PRSCatalog

        flips = PRSCatalog(cache_dir=root).strand_flips_path(SCORING_BUILD)
        if flips is None:
            console.print("[dim]No published strand-flip table: nothing flips.[/dim]")

    results = score_module(
        module, genotypes, callable_positions=positions, ancestry=ancestry, strand_flips=flips,
        reference_universe=universe, models=models,
    )
    if ancestry is None:
        console.print("[dim]No --ancestry: no published or analytic reference is placed.[/dim]")
    for result in results:
        _print_result(result)
    if output is not None:
        payload = {r.result_id: r.model_dump(mode="json") for r in results}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2))
        console.print(f"Wrote {output}")
