"""Read a compiled just-dna-format module and score its models strictly (A5).

A module (just-dna-format 0.13, compiled by just-dna-compiler) is one parquet per
table plus ``manifest.json``. The reader is an adapter over the format: the
manifest is read and verified with ``just_dna_format``, rows are validated with the
format's own row models, and nothing the format exports is reimplemented. Design:
``docs/module-consumer-plan.md``, "A5 design: the module reader".

* :func:`read_module` reads, verifies and builds every model a module carries:
  an ``identity`` model as additive terms, a ``multinomial_logit`` model as A6's
  :class:`~just_prs.multinomial.MultinomialModel`.
* A **bound** model (``pgs.parquet`` binds a PGS Catalog score to a model) has as
  its effective terms the Catalog base in ``catalog_score_terms.parquet`` with the
  module's overrides applied. The format exports no function for that, so the
  reader replays the compiler's rule (just-dna-compiler 0.13.1 to 0.14.2,
  ``catalog_scores._effective_terms``) and **refuses the module unless the replay
  hashes to the manifest's** ``effective_signature`` and the base to its
  ``scoring_digest``. The hash is the gate: a replay that drifted from the compiler
  cannot score.
* :func:`score_module` scores under ``ScoringContract.STRICT`` only: a missing
  genotype stays missing, an absent locus is hom-ref only inside the caller's
  callable set, nothing is filled from a frequency. It reads nothing from the
  network: ancestry, strand flips, callable positions and karyotype are passed in.

A model's result is keyed ``module:<module>/<model>``, never a PGS ID, so nothing
keyed on a Catalog ID (precomputed public results, reference-panel curves,
quarantine, absolute risk, curated direction) can attach to it; a bound model's
PGS ID is carried as provenance only.

``just_dna_format`` and polars are imported inside the functions (fork safety: no
Polars operation at import, ``CLAUDE.md``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from just_prs.karyotype import Karyotype, KaryotypeCall, XChromosomeCoding
from just_prs.models import PercentileResult, PRSResult
from just_prs.multinomial import (
    MultinomialEquation,
    MultinomialModel,
    MultinomialPrediction,
    MultinomialTerm,
    TermKey,
)

if TYPE_CHECKING:
    import polars as pl

    from just_prs.prs import ReferenceUniverse
    from just_prs.strand import StrandFlips

SCORING_BUILD = "GRCh38"
"""The one build the reader scores: the compiler's ``jdf1`` digest and placements are GRCh38."""

COVARIATE_CONSTANT = "constant"
"""The format's only covariate: an intercept row."""


class ModuleError(ValueError):
    """A module the reader refuses: unverifiable, the wrong build, or a model it cannot build."""


class ModelLink(StrEnum):
    """The links the reader builds (just-dna-format ``meta.link``)."""

    IDENTITY = "identity"
    MULTINOMIAL_LOGIT = "multinomial_logit"


class ModuleScoreStatus(StrEnum):
    """What :func:`score_module` gave one model."""

    SCORED = "scored"
    """An identity model at full weight-mass coverage."""
    PARTIAL = "partial"
    """An identity model below full coverage but at or above its floor: a partial sum."""
    COVERAGE_BELOW_FLOOR = "coverage_below_floor"
    """An identity model below its floor: no score."""
    COMPLETE = "complete"
    """A multinomial model with every term's dosage: probabilities given."""
    INCOMPLETE = "incomplete"
    """A multinomial model with a missing term: no probabilities."""


class ModuleTerm(BaseModel):
    """One locus term as the reader scores it (GRCh38, 1-based VCF POS)."""

    model_config = ConfigDict(frozen=True)

    key: str = Field(description="The term's locus as the module names it: rsID, else chrom:start:ref")
    rsid: str | None = None
    chrom: str | None = Field(default=None, description="None: the locus is unplaced, so always missing")
    pos: int | None = None
    ref: str | None = Field(default=None, description="Reference allele at the locus, when known")
    other_alleles: tuple[str, ...] = Field(
        default=(), description="The locus's non-counted alleles (the author's, else resolution's)"
    )
    effect_allele: str
    coefficient: float
    effect_allele_frequency: float | None = None
    from_catalog: bool = Field(
        default=False,
        description="A bound model's term kept as the Catalog gives it (takes that score's strand flips)",
    )

    @property
    def placed(self) -> bool:
        return self.chrom is not None and self.pos is not None

    @property
    def term_key(self) -> TermKey:
        return (self.key, self.effect_allele)


class BoundBinding(BaseModel):
    """A bound model's binding (``pgs.parquet``) and the manifest's comparison of it."""

    pgs_id: str
    catalog_identical: bool
    scoring_digest: str
    effective_signature: str
    alteration: int = 0


class AnalyticReference(BaseModel):
    """The compiler's HWE mean and SD over a model's complete effective score."""

    ancestry: str
    basis: str
    mean: float
    sd: float


class PublishedReference(BaseModel):
    """One cohort's published statistics for a model (``score_references.parquet``)."""

    ancestry: str | None
    cohort: str | None
    mean: float | None = None
    sd: float | None = None
    quantiles: list[tuple[float, float]] = Field(default_factory=list)
    pmid: str | None = None
    doi: str | None = None


class ModuleModel(BaseModel):
    """One model of a module, built and ready to score."""

    module: str
    model: str
    link: ModelLink
    phenotype: str | None = Field(default=None, description="Identity models: the outcome the score is for")
    terms: list[ModuleTerm] = Field(description="Locus terms (a multinomial model: every class's, deduplicated)")
    constant: float = Field(
        default=0.0,
        description="Identity models: the published starting value the sum begins from (no weight coverage, no SD)",
    )
    multinomial: MultinomialModel | None = None
    weight_coverage_floor: float = Field(
        default=1.0, description="The least weight-mass coverage a score is given at (empty cell: 1.0)"
    )
    training_ancestry: list[str] = Field(default_factory=list)
    bound: BoundBinding | None = None
    references: list[PublishedReference] = Field(default_factory=list)
    analytic: list[AnalyticReference] = Field(default_factory=list)

    @property
    def result_id(self) -> str:
        return f"module:{self.module}/{self.model}"


class Module(BaseModel):
    """A compiled module, verified, with its models built."""

    name: str
    path: Path
    genome_build: str
    models: dict[str, ModuleModel]


class ModuleReferenceResult(BaseModel):
    """A model's score placed against one reference."""

    ancestry: str | None
    cohort: str | None
    basis: str = Field(description="published_statistics, published_quantiles or the analytic basis")
    percentile: PercentileResult


class ModuleModelResult(BaseModel):
    """What :func:`score_module` gives one model."""

    module: str
    model: str
    result_id: str
    link: ModelLink
    status: ModuleScoreStatus
    bound_pgs_id: str | None = None
    catalog_identical: bool | None = None
    weight_mass_coverage: float | None = None
    weight_coverage_floor: float | None = None
    constant: float = Field(
        default=0.0, description="Identity models: the starting value included in prs_result.score"
    )
    missing_terms: list[TermKey] = Field(default_factory=list)
    prs_result: PRSResult | None = Field(
        default=None, description="Identity models at or above the floor: the strict engine's result"
    )
    prediction: MultinomialPrediction | None = None
    references: list[ModuleReferenceResult] = Field(default_factory=list)


# --- reading -------------------------------------------------------------------------------


def _table(path: Path, listed: set[str], name: str) -> list[dict[str, Any]]:
    """A listed table's rows without the leading ``module`` column; an unlisted one is empty."""
    import polars as pl

    filename = f"{name}.parquet"
    if filename not in listed:
        return []
    frame = pl.read_parquet(path / filename)
    return frame.drop("module", strict=False).to_dicts()


def _rows(model: type[BaseModel], rows: list[dict[str, Any]]) -> list[Any]:
    """Validate compiled rows with the format's row model, keeping only its own columns."""
    fields = set(model.model_fields)
    return [model.model_validate({k: v for k, v in row.items() if k in fields}) for row in rows]


def _authored_pair(row: dict[str, Any]) -> dict[str, Any]:
    """A compiled term row as the format's row model takes it.

    Resolution fills a term's ``ref`` alone (``_replacement`` in the compiler: "only an authored
    allele pair states the other allele"), and the row model refuses ``ref`` without ``alts``.
    The lone resolved ``ref`` is left out of validation; the reader reads it from the raw row.
    """
    if bool(row.get("ref")) != bool(row.get("alts")):
        return {k: v for k, v in row.items() if k not in ("ref", "alts")}
    return row


def read_module(path: Path | str) -> Module:
    """Read, verify and build a compiled module directory.

    Refuses (``ModuleError``) a module whose files do not hash to its manifest, one
    compiled on another build than GRCh38, a bound model whose replayed effective
    terms do not hash to the manifest's ``effective_signature``, and a model the
    reader cannot build (an identity model with two starting values, a bound model
    with one, a multinomial class without an intercept). A table the manifest does not list is absent, never an error.
    """
    from just_dna_format.integrity import IntegrityError, verify_manifest
    from just_dna_format.keys import key_text
    from just_dna_format.manifest import read_manifest
    from just_dna_format.meta import MetaRow, MetaSelectorError, parse_members
    from just_dna_format.pgs import CatalogScoreTermRow, PgsRow
    from just_dna_format.scoring import ModelTermRow, ScoreReferenceRow

    path = Path(path)
    manifest = read_manifest(path / "manifest.json")
    try:
        verify_manifest(path, manifest, require_marketplace=False)
    except IntegrityError as exc:
        raise ModuleError(f"{path}: the module does not verify against its manifest: {exc}") from exc
    if manifest.genome_build != SCORING_BUILD:
        raise ModuleError(
            f"{path}: compiled on {manifest.genome_build}; the reader scores {SCORING_BUILD} modules only"
        )
    name = manifest.identity.name
    listed = {entry.name for entry in manifest.artifact.files}

    meta = _rows(MetaRow, _table(path, listed, "meta"))
    raw_terms = _table(path, listed, "model_terms")
    terms = _rows(ModelTermRow, [_authored_pair(row) for row in raw_terms])
    catalog = _rows(CatalogScoreTermRow, _table(path, listed, "catalog_score_terms"))
    bindings = _rows(PgsRow, _table(path, listed, "pgs"))
    references = _rows(ScoreReferenceRow, _table(path, listed, "score_references"))
    analytic = _table(path, listed, "analytic_score_references")

    # A model handle is free text the format compares by ``key_text`` (whitespace collapsed,
    # case folded), as the compiler groups rows: ``Foo`` in one table and ``foo`` in another
    # are one model. Every table is keyed by it; the model keeps the spelling its binding or
    # meta row writes, else its first term's.
    spelling: dict[str, str] = {}

    def handle_key(raw_handle: str) -> str:
        key = key_text(raw_handle)
        spelling.setdefault(key, raw_handle)
        return key

    outcomes: dict[str, list[Any]] = defaultdict(list)
    for row in meta:
        if row.link is None:
            continue
        try:
            members = parse_members(row.members)
        except MetaSelectorError as exc:
            raise ModuleError(f"{path}: meta members {row.members!r}: {exc}") from exc
        handles = [value for member in members if member.table == "model_terms"
                   for column, value in member.conditions if column == "model"]
        if len(handles) != 1:
            raise ModuleError(f"{path}: meta row {row.members!r} must name one model")
        outcomes[handle_key(handles[0])].append(row)

    bound_models = {
        key_text(handle): entry
        for handle, entry in (manifest.scoring.bound_models if manifest.scoring is not None else {}).items()
    }
    bound_by_model = {handle_key(row.model): row for row in bindings if row.model is not None}
    by_model: dict[str, list[tuple[Any, dict[str, Any]]]] = defaultdict(list)
    for row, raw in zip(terms, raw_terms, strict=True):
        by_model[handle_key(row.model)].append((row, raw))
    base_by_pgs: dict[str, list[Any]] = defaultdict(list)
    for row in catalog:
        base_by_pgs[row.pgs_id].append(row)

    models: dict[str, ModuleModel] = {}
    for key in sorted(set(outcomes) | set(bound_by_model)):
        handle = spelling[key]
        rows = outcomes.get(key, [])
        links = {row.link for row in rows} or {ModelLink.IDENTITY.value}
        if len(links) != 1:
            raise ModuleError(f"{path}: model {handle!r} has outcome rows with links {sorted(links)}")
        link = ModelLink(links.pop())
        refs = _published_references([r for r in references if key_text(r.model) == key])
        hwe = [
            AnalyticReference(ancestry=r["ancestry"], basis=r["basis"], mean=r["mean"], sd=r["sd"])
            for r in analytic if key_text(r["model"]) == key
        ]
        binding = bound_by_model.get(key)
        if binding is not None:
            models[handle] = _bound_model(
                path, name, handle, binding, base_by_pgs.get(binding.pgs_id, []),
                by_model.get(key, []), bound_models.get(key), refs, hwe, rows,
            )
        elif link is ModelLink.IDENTITY:
            models[handle] = _identity_model(path, name, handle, rows, by_model.get(key, []), refs, hwe)
        else:
            models[handle] = _multinomial_model(path, name, handle, rows, by_model.get(key, []))
    return Module(name=name, path=path, genome_build=manifest.genome_build, models=models)


def _published_references(rows: Sequence[Any]) -> list[PublishedReference]:
    """One reference per (ancestry, cohort): its mean, SD and quantiles together."""
    grouped: dict[tuple[str | None, str | None], PublishedReference] = {}
    for row in rows:
        ref = grouped.setdefault(
            (row.ancestry, row.cohort),
            PublishedReference(ancestry=row.ancestry, cohort=row.cohort, pmid=row.pmid, doi=row.doi),
        )
        if row.statistic == "mean":
            ref.mean = row.value
        elif row.statistic == "sd":
            ref.sd = row.value
        elif row.statistic == "quantile":
            ref.quantiles.append((float(row.level), row.value))
    for ref in grouped.values():
        ref.quantiles.sort()
    return list(grouped.values())


def _floor_and_ancestry(rows: Sequence[Any]) -> tuple[float, list[str]]:
    floors = {row.weight_coverage_floor for row in rows if row.weight_coverage_floor is not None}
    ancestry = sorted({a for row in rows for a in (row.training_ancestry or [])})
    if len(floors) > 1:
        raise ModuleError(f"outcome rows state several floors {sorted(floors)}")
    return (floors.pop() if floors else 1.0), ancestry


def _site_alleles(raw: dict[str, Any], row: Any) -> tuple[str | None, int | None, str | None, list[str]]:
    """A term's placement and site alleles: its own, else its one resolution locus's."""
    chrom, start, ref = row.chrom, row.start, raw.get("ref")
    alts = [a for a in (raw.get("alts") or "").split(",") if a.strip()]
    loci = raw.get("resolution_loci") or []
    if chrom is not None and start is not None:
        loci = [l for l in loci if l.get("chrom") == str(chrom) and l.get("start") == start]
    if len(loci) == 1:
        locus = loci[0]
        chrom = chrom if chrom is not None else locus.get("chrom")
        start = start if start is not None else locus.get("start")
        ref = ref or locus.get("ref")
        if not alts:
            alts = [a for a in (locus.get("alts") or "").split(",") if a.strip()]
    return (str(chrom) if chrom is not None else None), start, ref, alts


def _locus_term(raw: dict[str, Any], row: Any) -> ModuleTerm:
    if row.effect_allele is None:
        raise ModuleError(f"model {row.model!r}: a locus term needs an effect allele")
    chrom, start, ref, alts = _site_alleles(raw, row)
    effect = row.effect_allele.upper()
    alleles = [a.upper() for a in ([ref] if ref else []) + alts]
    others = tuple(dict.fromkeys(a for a in alleles if a != effect))
    key = row.rsid.lower() if row.rsid else (row.variant_key or f"{chrom}:{start}:{ref}")
    return ModuleTerm(
        key=key, rsid=row.rsid, chrom=chrom, pos=start, ref=ref.upper() if ref else None,
        other_alleles=others, effect_allele=effect, coefficient=row.coefficient,
        effect_allele_frequency=row.effect_allele_frequency,
    )


def _identity_model(
    path: Path, module: str, handle: str, outcomes: Sequence[Any],
    rows: Sequence[tuple[Any, dict[str, Any]]], refs: list[PublishedReference],
    analytic: list[AnalyticReference],
) -> ModuleModel:
    label = f"{path}: identity model {handle!r}"
    covariates = [row for row, _ in rows if row.covariate is not None]
    unknown = sorted({row.covariate for row in covariates if row.covariate != COVARIATE_CONSTANT})
    if unknown:
        raise ModuleError(f"{label} has covariates the reader does not know: {unknown}")
    if len(covariates) > 1:
        raise ModuleError(f"{label} has {len(covariates)} starting values (covariate=constant); it may have one")
    if any(row.phenotype for row in covariates):
        raise ModuleError(f"{label}: its starting value names a phenotype")
    if covariates and len(rows) == 1:
        raise ModuleError(f"{label} has a starting value and no locus term")
    floor, ancestry = _floor_and_ancestry(outcomes)
    phenotypes = {row.phenotype for row in outcomes if row.phenotype}
    return ModuleModel(
        module=module, model=handle, link=ModelLink.IDENTITY,
        phenotype=phenotypes.pop() if len(phenotypes) == 1 else None,
        terms=[_locus_term(raw, row) for row, raw in rows if row.covariate is None],
        constant=covariates[0].coefficient if covariates else 0.0,
        weight_coverage_floor=floor, training_ancestry=ancestry, references=refs, analytic=analytic,
    )


def _multinomial_model(
    path: Path, module: str, handle: str, outcomes: Sequence[Any],
    rows: Sequence[tuple[Any, dict[str, Any]]],
) -> ModuleModel:
    reference = [row.phenotype for row in outcomes if not row.versus]
    if len(reference) != 1 or reference[0] is None:
        raise ModuleError(f"{path}: multinomial model {handle!r} needs one reference class (empty versus)")
    classes = [row.phenotype for row in outcomes if row.versus]
    if any(row.versus != reference[0] for row in outcomes if row.versus):
        raise ModuleError(f"{path}: multinomial model {handle!r}: every class must be versus {reference[0]!r}")
    intercepts: dict[str, float] = {}
    class_terms: dict[str, list[MultinomialTerm]] = defaultdict(list)
    loci: dict[TermKey, ModuleTerm] = {}
    for row, raw in rows:
        if row.phenotype not in classes:
            raise ModuleError(f"{path}: model {handle!r} has a term for unknown class {row.phenotype!r}")
        if row.covariate == COVARIATE_CONSTANT:
            if row.phenotype in intercepts:
                raise ModuleError(f"{path}: model {handle!r} class {row.phenotype!r} has two intercepts")
            intercepts[row.phenotype] = row.coefficient
            continue
        term = _locus_term(raw, row)
        loci.setdefault(term.term_key, term.model_copy(update={"coefficient": 0.0}))
        class_terms[row.phenotype].append(
            MultinomialTerm(locus=term.key, effect_allele=term.effect_allele, coefficient=row.coefficient)
        )
    missing = [c for c in classes if c not in intercepts]
    if missing:
        raise ModuleError(f"{path}: model {handle!r}: classes {missing} have no intercept (covariate=constant)")
    floor, ancestry = _floor_and_ancestry(outcomes)
    return ModuleModel(
        module=module, model=handle, link=ModelLink.MULTINOMIAL_LOGIT,
        terms=list(loci.values()),
        multinomial=MultinomialModel(
            reference_class=reference[0],
            equations={c: MultinomialEquation(intercept=intercepts[c], terms=class_terms[c]) for c in classes},
        ),
        weight_coverage_floor=floor, training_ancestry=ancestry,
    )


# --- bound models: the override replay -----------------------------------------------------

_EFFECTIVE_FIELDS = (
    "rsid", "chrom", "start", "effect_allele", "other_allele", "coefficient", "effect_allele_frequency",
)


class _EffectiveTerm(BaseModel):
    """The compiler's canonical scoring fields of one effective term (its ``_EffectiveTerm``)."""

    rsid: str | None
    chrom: str | None
    start: int | None
    effect_allele: str
    other_allele: str | None
    coefficient: float
    effect_allele_frequency: float | None


def _locus_key(term: Any) -> tuple[Any, ...]:
    from just_dna_format.keys import row_key

    fields = ("chrom", "start") if term.chrom is not None and term.start is not None else ("rsid",)
    return row_key(term, fields)


def _replacement(edit: Any, base: _EffectiveTerm | None, counted: str) -> _EffectiveTerm:
    from just_dna_format.keys import key_allele, key_compared, key_rsid

    if edit.ref and edit.alts:
        alleles = {key_allele("other_allele", a) for a in (edit.ref, *edit.alts.split(",")) if a.strip()}
    elif base:
        alleles = {key_allele("other_allele", a) for a in (base.effect_allele, base.other_allele) if a}
    else:
        alleles = set()
    others = alleles - {counted}
    other = ",".join(sorted(others)) if (edit.alts or len(others) == 1) and others else None
    chrom, start = edit.chrom, edit.start
    if chrom is None or start is None:
        chrom, start = (base.chrom, base.start) if base else (None, None)
    rsid = edit.rsid or (base.rsid if base else None)
    return _EffectiveTerm(
        rsid=key_rsid(rsid) if rsid else None,
        chrom=key_compared("chrom", chrom) if chrom else None,
        start=start,
        effect_allele=counted,
        other_allele=other,
        coefficient=edit.coefficient,
        effect_allele_frequency=edit.effect_allele_frequency,
    )


def effective_terms(base: Sequence[Any], edits: Sequence[Any]) -> tuple[list[_EffectiveTerm], set[int]]:
    """A bound score's effective terms: the Catalog base with the module's overrides applied.

    A replay of just-dna-compiler ``catalog_scores._effective_terms`` (0.13.1 to 0.14.2) (COMPILER.md, bound-score
    overrides): an override matches a base term by placed position, else by canonical rsID; one effect
    allele at a site is replaced, several must name one; a zero coefficient deletes; a new key adds; a
    second edit of one term is refused. Every edit is matched against the pristine base before any is
    applied. Returns the terms and the ``id()`` of those kept as the Catalog gives them. Only a replay
    that hashes to the manifest's ``effective_signature`` is used (``read_module``); the compiler's own
    public replay (its RM680) replaces this one once released.
    """
    from just_dna_format.keys import key_allele, key_rsid, row_key

    by_place: dict[tuple[Any, ...], dict[str, _EffectiveTerm]] = defaultdict(dict)
    by_id: dict[str, set[tuple[Any, ...]]] = defaultdict(set)
    needs_ids = any(len(_locus_key(edit)) == 1 for edit in edits)
    for row in base:
        place = _locus_key(row)
        term = _EffectiveTerm.model_validate(dict(zip(_EFFECTIVE_FIELDS, row_key(row, _EFFECTIVE_FIELDS), strict=True)))
        if term.effect_allele in by_place[place]:
            raise ModuleError(f"repeated locus {place} with effect allele {term.effect_allele} in the Catalog terms")
        by_place[place][term.effect_allele] = term
        if needs_ids and term.rsid is not None:
            by_id[term.rsid].add(place)
    replacements: dict[tuple[tuple[Any, ...], str], _EffectiveTerm | None] = {}
    for edit in edits:
        if edit.covariate is not None or edit.phenotype is not None:
            raise ModuleError("a bound score takes only locus terms with no phenotype")
        place = _locus_key(edit)
        if len(place) == 1 and edit.rsid is not None:
            matches = by_id.get(key_rsid(edit.rsid), set())
            if len(matches) > 1:
                raise ModuleError(f"unplaced rsID {edit.rsid} matches {len(matches)} Catalog loci")
            if matches:
                place = next(iter(matches))
        if edit.effect_allele is None:
            raise ModuleError("an override needs an effect allele")
        counted = key_allele("effect_allele", edit.effect_allele)
        alleles = by_place[place]
        if len(alleles) > 1 and counted not in alleles:
            raise ModuleError(f"override effect allele {counted} matches none of {sorted(alleles)} at {place}")
        allele = next(iter(alleles)) if len(alleles) == 1 else counted
        target = (place, allele)
        if target in replacements:
            raise ModuleError(f"two overrides of one term at {place}, effect allele {allele}")
        original = alleles.get(allele)
        replacements[target] = None if edit.coefficient == 0 else _replacement(edit, original, counted)
    for (place, allele), replacement in replacements.items():
        by_place[place].pop(allele, None)
        if replacement is not None:
            by_place[place][replacement.effect_allele] = replacement
    replaced = {id(t) for t in replacements.values() if t is not None}
    terms = [term for alleles in by_place.values() for term in alleles.values()]
    return terms, {id(t) for t in terms if id(t) not in replaced}


def _bound_model(
    path: Path, module: str, handle: str, binding: Any, base: Sequence[Any],
    edits: Sequence[tuple[Any, dict[str, Any]]], summary: Any, refs: list[PublishedReference],
    analytic: list[AnalyticReference], outcomes: Sequence[Any],
) -> ModuleModel:
    from just_dna_format.integrity import fact_signature
    from just_dna_format.pgs import scoring_digest

    label = f"{path}: bound model {handle!r} ({binding.pgs_id})"
    if summary is None:
        raise ModuleError(f"{label}: the manifest records no comparison (scoring.bound_models)")
    if not base:
        raise ModuleError(f"{label}: no catalog_score_terms rows")
    if any(row.source_build != SCORING_BUILD for row in base):
        raise ModuleError(f"{label}: Catalog terms are not {SCORING_BUILD}")
    if any(row.link not in (None, ModelLink.IDENTITY.value) for row in outcomes):
        raise ModuleError(f"{label}: a bound model is additive (link identity)")
    digest = scoring_digest(base)
    if digest != summary.scoring_digest:
        raise ModuleError(f"{label}: Catalog terms hash to {digest}, the manifest says {summary.scoring_digest}")
    terms, kept = effective_terms(base, [row for row, _ in edits])
    signature = fact_signature(terms, _EFFECTIVE_FIELDS)
    if signature != summary.effective_signature:
        raise ModuleError(
            f"{label}: the replayed effective terms hash to {signature}, the manifest says "
            f"{summary.effective_signature}; the reader's override replay does not match the compiler's"
        )
    # An override states its locus's REF (authored, or filled by resolution); a Catalog term has none.
    edit_ref: dict[object, str] = {}
    for row, raw in edits:
        chrom, start, ref, _ = _site_alleles(raw, row)
        if ref:
            if row.rsid:
                edit_ref[row.rsid.lower()] = ref.upper()
            if chrom is not None and start is not None:
                edit_ref[(chrom, start)] = ref.upper()
    built = [
        ModuleTerm(
            key=t.rsid or f"{t.chrom}:{t.start}",
            rsid=t.rsid, chrom=t.chrom, pos=t.start,
            ref=None if id(t) in kept else edit_ref.get((t.chrom, t.start)) or edit_ref.get(t.rsid or ""),
            other_alleles=tuple(a for a in (t.other_allele or "").split(",") if a),
            effect_allele=t.effect_allele, coefficient=t.coefficient,
            effect_allele_frequency=t.effect_allele_frequency,
            from_catalog=id(t) in kept,
        )
        for t in terms
    ]
    floor = binding.weight_coverage_floor
    return ModuleModel(
        module=module, model=handle, link=ModelLink.IDENTITY, terms=built,
        weight_coverage_floor=1.0 if floor is None else floor,
        training_ancestry=sorted(binding.training_ancestry or []),
        bound=BoundBinding(
            pgs_id=binding.pgs_id, catalog_identical=summary.catalog_identical,
            scoring_digest=summary.scoring_digest, effective_signature=summary.effective_signature,
            alteration=summary.alteration,
        ),
        references=refs if summary.catalog_identical else [],
        analytic=analytic,
    )


# --- scoring -------------------------------------------------------------------------------


def _with_constant(result: PRSResult, constant: float) -> PRSResult:
    """The engine's sum on the paper's scale: the score and its matched-terms mean start from
    ``constant``; the SD, and so the z-score and percentile, do not move."""
    if constant == 0.0:
        return result
    mean = result.theoretical_mean
    return result.model_copy(update={
        "score": result.score + constant,
        "theoretical_mean": None if mean is None else mean + constant,
    })


def _analytic_mean(model: ModuleModel, hwe: AnalyticReference) -> float | None:
    """The analytic mean on the scale of the score.

    Without a constant it is the compiler's. With one, the format does not say whether the
    table's mean includes it, so it is rebuilt from the terms' own frequencies (the compiler
    writes the row only when every term has one): right under either reading, never twice.
    """
    if model.constant == 0.0:
        return hwe.mean
    products = [
        2 * t.effect_allele_frequency * t.coefficient for t in model.terms if t.effect_allele_frequency is not None
    ]
    if len(products) != len(model.terms):
        return None
    return math.fsum([model.constant, *products])


def _scoring_frame(terms: Sequence[ModuleTerm]) -> pl.LazyFrame:
    """Placed terms in the harmonized scoring-file shape the engines read."""
    import polars as pl

    placed = [t for t in terms if t.placed]
    return pl.DataFrame(
        {
            "rsID": [t.rsid for t in placed],
            "hm_chr": [t.chrom for t in placed],
            "hm_pos": [t.pos for t in placed],
            "effect_allele": [t.effect_allele for t in placed],
            "other_allele": [t.other_alleles[0] if len(t.other_alleles) == 1 else None for t in placed],
            "hm_inferOtherAllele": ["/".join(t.other_alleles) if len(t.other_alleles) > 1 else None for t in placed],
            "effect_weight": [t.coefficient for t in placed],
            "reference_allele": [t.ref for t in placed],
            "allelefrequency_effect": [t.effect_allele_frequency for t in placed],
        },
        schema={
            "rsID": pl.Utf8, "hm_chr": pl.Utf8, "hm_pos": pl.Int64, "effect_allele": pl.Utf8,
            "other_allele": pl.Utf8, "hm_inferOtherAllele": pl.Utf8, "effect_weight": pl.Float64,
            "reference_allele": pl.Utf8, "allelefrequency_effect": pl.Float64,
        },
    ).lazy()


def _model_flips(model: ModuleModel, strand_flips: StrandFlips | None) -> pl.DataFrame | None:
    """A bound model's Catalog-kept rows' flips, relabelled to its result id; nothing else flips."""
    import polars as pl

    from just_prs.strand import flips_for_score

    if model.bound is None or strand_flips is None:
        return None
    flips = flips_for_score(strand_flips, model.bound.pgs_id)
    if flips is None:
        return None
    kept = pl.DataFrame(
        {
            "chrom": [t.chrom for t in model.terms if t.from_catalog and t.placed],
            "pos": [t.pos for t in model.terms if t.from_catalog and t.placed],
            "effect_allele": [t.effect_allele for t in model.terms if t.from_catalog and t.placed],
        },
        schema={"chrom": pl.Utf8, "pos": pl.Int64, "effect_allele": pl.Utf8},
    )
    flips = flips.join(kept, on=["chrom", "pos", "effect_allele"], how="semi")
    if flips.height == 0:
        return None
    return flips.with_columns(pl.lit(model.result_id.upper()).alias("pgs_id"))


def _term_statuses(
    model: ModuleModel, genotypes_parquet: Path, callable_positions: Path | pl.DataFrame | None,
    karyotype: Karyotype | KaryotypeCall | str | None, x_coding: XChromosomeCoding | str,
    flips: pl.DataFrame | None, memory_limit: str | None, universe: ReferenceUniverse | None,
) -> dict[TermKey, float | None]:
    """Each term's strict dose (observed, callable reference) or None (missing), via the extractor."""
    import tempfile

    import polars as pl

    from just_prs.contributions import extract_prs_contributions
    from just_prs.prs import ScoringContract

    doses: dict[TermKey, float | None] = {t.term_key: None for t in model.terms}
    placed = [t for t in model.terms if t.placed]
    if not placed:
        return doses
    by_site = {(t.chrom, t.pos, t.effect_allele): t.term_key for t in placed}
    frame = _scoring_frame([t.model_copy(update={"coefficient": 1.0}) for t in placed])
    with tempfile.TemporaryDirectory(prefix="module-terms-") as tmp:
        out = Path(tmp) / "terms.parquet"
        result = extract_prs_contributions(
            vcf_path=genotypes_parquet,
            scoring_file=frame,
            pgs_id=model.result_id,
            genotypes_parquet=genotypes_parquet,
            memory_limit=memory_limit,
            reference_restoration=callable_positions if callable_positions is not None else False,
            reference_universe=universe,
            output=out,
            sample_karyotype=karyotype,
            x_coding=x_coding,
            strand_flips=flips,
            scoring_contract=ScoringContract.STRICT,
        )
        rows = result.contributions.select("chrom", "pos", "effect_allele", "dosage", "status", "strand_flipped").collect()
    flipped_back = {"A": "T", "C": "G", "G": "C", "T": "A"}
    for row in rows.iter_rows(named=True):
        effect = row["effect_allele"]
        if row["strand_flipped"]:
            effect = flipped_back.get(effect, effect)
        key = by_site.get((str(row["chrom"]), int(row["pos"]), effect))
        if key is None:
            continue
        if row["status"] in ("observed", "callable_reference") and row["dosage"] is not None:
            doses[key] = float(row["dosage"])
    return doses


def _place(model: ModuleModel, result: PRSResult, ancestry: str | None, coverage: float | None) -> list[ModuleReferenceResult]:
    """A model's score against the references the sample's ancestry has (none without one)."""
    from just_prs.models import PercentileMethod
    from just_prs.prs import strict_coverage_is_full
    from just_prs.prs_catalog import published_percentile

    placed: list[ModuleReferenceResult] = []
    if ancestry is None:
        return placed
    target = ancestry.upper()
    for ref in model.references:
        if ref.ancestry is None or ref.ancestry.upper() != target:
            continue
        if ref.quantiles:
            pct = published_percentile(
                result.score, mean=ref.mean or 0.0, std=ref.sd, quantiles=ref.quantiles,
                weight_mass_coverage=coverage,
            )
        elif ref.sd is not None and ref.sd > 0:
            pct = published_percentile(result.score, mean=ref.mean or 0.0, std=ref.sd, weight_mass_coverage=coverage)
        else:
            continue
        placed.append(ModuleReferenceResult(ancestry=ref.ancestry, cohort=ref.cohort, basis=pct.method, percentile=pct))
    if strict_coverage_is_full(coverage):
        for hwe in model.analytic:
            if hwe.ancestry.upper() != target or not hwe.sd > 0:
                continue
            mean = _analytic_mean(model, hwe)
            if mean is None:
                continue
            pct = published_percentile(
                result.score, mean=mean, std=hwe.sd, statistics_basis=PercentileMethod.THEORETICAL,
            )
            placed.append(ModuleReferenceResult(ancestry=hwe.ancestry, cohort=None, basis=hwe.basis, percentile=pct))
    return placed


def score_module(
    module: Module,
    genotypes_parquet: Path | str,
    *,
    callable_positions: Path | pl.DataFrame | None = None,
    ancestry: str | None = None,
    sample_karyotype: Karyotype | KaryotypeCall | str | None = None,
    x_coding: XChromosomeCoding | str = XChromosomeCoding.COPIES,
    strand_flips: StrandFlips | None = None,
    reference_universe: ReferenceUniverse | None = None,
    models: Sequence[str] | None = None,
    memory_limit: str | None = None,
) -> list[ModuleModelResult]:
    """Score a module's models on one normalized genome, under the strict contract only.

    Args:
        module: From :func:`read_module`.
        genotypes_parquet: A normalized genotypes parquet (``normalize_vcf`` / ``normalize_array``).
        callable_positions: The ``(chrom, pos)`` positions the caller proved callable. Inside it
            an absent locus of a variant-only input is hom-ref; outside it, missing. None: present
            calls only.
        ancestry: The sample's inferred superpopulation. Only references of exactly that ancestry
            are used; None uses none (no default ancestry).
        sample_karyotype, x_coding: As in ``compute_prs_duckdb``.
        reference_universe: A prepared reference-allele universe (``prepare_reference_universe``).
            A term without its own REF (a Catalog term) takes the universe's, so inside the
            callable set it can be a callable reference; outside the set it changes nothing.
        strand_flips: The published strand-flip table. A bound model's terms kept as the Catalog
            gives them take that score's rows; a module's own term takes none.
        models: Model handles to score; default all.
        memory_limit: DuckDB memory limit, as in the engines.

    An identity model's ``constant`` (``covariate=constant``, just-dna-format 0.16) starts the
    sum: it is in the score and in the theoretical and analytic means, never in an SD or in
    weight coverage. A published mean or quantile already includes it.

    An identity model below its ``weight_coverage_floor`` gets no score
    (``coverage_below_floor``, with the missing terms); at or above it, the strict
    engine's result, ``partial`` below full coverage. Published references are placed
    by A7's rule (withheld from a partial sum); the compiler's analytic reference only
    at full coverage; below it the result keeps its matched-terms statistics (A4). A
    bound model whose terms are not the Catalog's (``catalog_identical`` false) gets no
    published reference. A multinomial model needs every term's dosage.
    """
    from just_prs.multinomial import evaluate_multinomial
    from just_prs.prs import ScoringContract, compute_prs_duckdb

    genotypes_parquet = Path(genotypes_parquet)
    wanted = list(module.models) if models is None else list(models)
    unknown = [m for m in wanted if m not in module.models]
    if unknown:
        raise ModuleError(f"module {module.name!r} has no models {unknown}")
    results: list[ModuleModelResult] = []
    for handle in wanted:
        model = module.models[handle]
        flips = _model_flips(model, strand_flips)
        common = dict(
            module=module.name, model=handle, result_id=model.result_id, link=model.link,
            bound_pgs_id=model.bound.pgs_id if model.bound else None,
            catalog_identical=model.bound.catalog_identical if model.bound else None,
            constant=model.constant,
        )
        if model.link is ModelLink.MULTINOMIAL_LOGIT:
            assert model.multinomial is not None
            doses = _term_statuses(
                model, genotypes_parquet, callable_positions, sample_karyotype, x_coding, flips, memory_limit,
                reference_universe,
            )
            prediction = evaluate_multinomial(model.multinomial, doses)
            results.append(ModuleModelResult(
                **common,
                status=ModuleScoreStatus.COMPLETE if prediction.complete else ModuleScoreStatus.INCOMPLETE,
                missing_terms=prediction.missing_terms, prediction=prediction,
            ))
            continue
        total = math.fsum(abs(t.coefficient) for t in model.terms)
        result = compute_prs_duckdb(
            vcf_path=genotypes_parquet,
            scoring_file=_scoring_frame(model.terms),
            genome_build=SCORING_BUILD,
            pgs_id=model.result_id,
            genotypes_parquet=genotypes_parquet,
            memory_limit=memory_limit,
            reference_restoration=callable_positions if callable_positions is not None else False,
            reference_universe=reference_universe,
            sample_karyotype=sample_karyotype,
            x_coding=x_coding,
            strand_flips=flips,
            scoring_contract=ScoringContract.STRICT,
        )
        result = _with_constant(result, model.constant)
        matched = result.weight_mass_matched or 0.0
        coverage = matched / total if total > 0 else None
        floor = model.weight_coverage_floor
        missing: list[TermKey] = []
        if coverage is None or coverage < 1.0:
            doses = _term_statuses(
                model, genotypes_parquet, callable_positions, sample_karyotype, x_coding, flips, memory_limit,
                reference_universe,
            )
            missing = [key for key, dose in doses.items() if dose is None]
        from just_prs.prs import strict_coverage_is_full

        full = strict_coverage_is_full(coverage)
        if not full and (coverage is None or coverage < floor - 1e-9):
            results.append(ModuleModelResult(
                **common, status=ModuleScoreStatus.COVERAGE_BELOW_FLOOR, weight_mass_coverage=coverage,
                weight_coverage_floor=floor, missing_terms=missing,
            ))
            continue
        results.append(ModuleModelResult(
            **common,
            status=ModuleScoreStatus.SCORED if full else ModuleScoreStatus.PARTIAL,
            weight_mass_coverage=coverage, weight_coverage_floor=floor, missing_terms=missing,
            prs_result=result, references=_place(model, result, ancestry, coverage),
        ))
    return results
