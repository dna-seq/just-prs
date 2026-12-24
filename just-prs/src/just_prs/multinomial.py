"""Evaluate a multinomial-logit prediction model (A6).

just-dna-format modules can carry IrisPlex-style models (``link =
multinomial_logit``): several outcome classes, one of them the reference class.
Each other class has one equation, an intercept (``covariate = constant``) plus a
coefficient per counted allele. Its linear predictor is the intercept plus the
sum of each coefficient times the copies of its allele. The reference class's
predictor is zero, and one softmax over all classes gives the probabilities.

The format's contract (just-dna-compiler ``docs/CONSUMING.md``, ``SCHEMAS.md``):
a multinomial model needs every term. A missing genotype is reported as missing
and gives no prediction. It is never filled from a frequency, the predictor is
never summed over the terms that happen to be present, and the classes are
never renormalised over a subset. An intercept is never invented (D18: the
HIrisPlex-S skin model was dropped because its intercepts are unpublished).

Pure logic: no I/O, no catalog, no genotype matching. Turning a sample's calls
into the dosages keyed here (allele-aware matching, strand, karyotype, proven
callability) belongs to the module reader, through the strict scoring path.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from pydantic import BaseModel, Field, model_validator

TermKey = tuple[str, str]
"""``(locus, effect_allele)``: one counted allele, as the format keys a term."""

_WHOLE_COPIES = frozenset({0, 1, 2})


class MultinomialTerm(BaseModel):
    """One counted allele's coefficient in one class's equation."""

    locus: str = Field(min_length=1, description="The locus as the module names it (rsID or variant key)")
    effect_allele: str = Field(min_length=1, description="The counted allele")
    coefficient: float = Field(description="Per-copy weight on the class's log-odds against the reference class")

    @property
    def key(self) -> TermKey:
        return (self.locus, self.effect_allele)


class MultinomialEquation(BaseModel):
    """The linear predictor of one non-reference class."""

    intercept: float = Field(description="The class's constant; required, never defaulted")
    terms: list[MultinomialTerm] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> MultinomialEquation:
        if not math.isfinite(self.intercept):
            raise ValueError(f"intercept {self.intercept} is not finite")
        seen: set[TermKey] = set()
        for term in self.terms:
            if not math.isfinite(term.coefficient):
                raise ValueError(f"coefficient {term.coefficient} of {term.key} is not finite")
            if term.key in seen:
                raise ValueError(f"term {term.key} is listed twice in one equation")
            seen.add(term.key)
        return self


class MultinomialModel(BaseModel):
    """A ``multinomial_logit`` model: a reference class and one equation per other class."""

    reference_class: str = Field(min_length=1)
    equations: dict[str, MultinomialEquation]

    @model_validator(mode="after")
    def _check(self) -> MultinomialModel:
        if not self.equations:
            raise ValueError("a multinomial model needs at least one class besides the reference class")
        if self.reference_class in self.equations:
            raise ValueError(
                f"the reference class {self.reference_class!r} has no equation: its predictor is zero"
            )
        return self

    @property
    def classes(self) -> list[str]:
        """Every class, the reference class first, then the equations in their given order."""
        return [self.reference_class, *self.equations]

    @property
    def term_keys(self) -> list[TermKey]:
        """Every distinct counted allele the model reads, in first-seen order."""
        keys: dict[TermKey, None] = {}
        for equation in self.equations.values():
            for term in equation.terms:
                keys.setdefault(term.key, None)
        return list(keys)


class MultinomialPrediction(BaseModel):
    """Probabilities per class, or the terms that kept the model from predicting."""

    complete: bool = Field(description="True when every term had a dosage")
    probabilities: dict[str, float] | None = Field(
        default=None, description="Per class, the reference class included; they sum to 1. None when incomplete"
    )
    linear_predictors: dict[str, float] | None = Field(
        default=None, description="Per class (the reference class at 0). None when incomplete"
    )
    missing_terms: list[TermKey] = Field(
        default_factory=list, description="Terms without a dosage; any one withholds the prediction"
    )


def _checked_dosage(key: TermKey, dosage: float | int) -> int:
    value = float(dosage)
    if not math.isfinite(value) or value != int(value) or int(value) not in _WHOLE_COPIES:
        raise ValueError(
            f"dosage {dosage!r} of {key} is not a whole copy count in {{0, 1, 2}}: "
            "a fractional dosage is an imputed one"
        )
    return int(value)


def evaluate_multinomial(
    model: MultinomialModel, dosages: Mapping[TermKey, float | int | None]
) -> MultinomialPrediction:
    """Evaluate ``model`` for one sample.

    ``dosages`` maps ``(locus, effect_allele)`` to the copies of that allele the
    sample carries (0, 1 or 2; 0 or 1 where one copy is carried), or to None when
    the genotype is missing. A term shared by several equations reads one dosage.
    Any term without a dosage gives an incomplete prediction with no numbers.
    Raises ``ValueError`` for a dosage that is not a whole copy count.
    """
    missing: list[TermKey] = []
    checked: dict[TermKey, int] = {}
    for key in model.term_keys:
        dosage = dosages.get(key)
        if dosage is None:
            missing.append(key)
        else:
            checked[key] = _checked_dosage(key, dosage)
    if missing:
        return MultinomialPrediction(complete=False, missing_terms=missing)

    predictors = {model.reference_class: 0.0}
    for name, equation in model.equations.items():
        predictors[name] = equation.intercept + math.fsum(
            term.coefficient * checked[term.key] for term in equation.terms
        )
    # One softmax over every class, the largest predictor subtracted so exp never overflows.
    top = max(predictors.values())
    weights = {name: math.exp(value - top) for name, value in predictors.items()}
    total = math.fsum(weights.values())
    return MultinomialPrediction(
        complete=True,
        probabilities={name: weight / total for name, weight in weights.items()},
        linear_predictors=predictors,
    )
