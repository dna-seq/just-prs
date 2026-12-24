"""A6: the multinomial-logit evaluator (docs/module-consumer-plan.md, "A6 design").

Ground truth is HIrisPlex (Walsh et al. 2014, Forensic Sci Int Genet, PMID 24528593,
Supplementary Table 3; no licence stated, the numbers are facts). Only the numbers
these tests use are copied: the eye model's two intercepts and six coefficients
per class, and the hair and hair-shade intercepts. With every dosage 0 the three
models must give the authors' workbook's printed probabilities, as
just-dna-compiler's reference_examples/hirisplex README records them.
"""

from __future__ import annotations

import itertools
import math

import pytest
from pydantic import ValidationError

from just_prs.multinomial import (
    MultinomialEquation,
    MultinomialModel,
    MultinomialTerm,
    evaluate_multinomial,
)

EYE_LOCI = [
    ("rs12913832", "A"), ("rs1800407", "T"), ("rs12896399", "T"),
    ("rs16891982", "C"), ("rs1393350", "A"), ("rs12203592", "T"),
]
EYE_INTERCEPTS = {"intermediate": -2.3640093, "brown": -2.6415884}
EYE_COEFFICIENTS = {
    "intermediate": [3.1627512, -0.3869865, -0.5080515, 0.5304902, -0.2088037, -0.0019755],
    "brown": [5.412669, -1.3480642, -0.7537442, 1.464204, -0.4246789, -0.6515579],
}


def _equation(intercept: float, coefficients: list[float]) -> MultinomialEquation:
    return MultinomialEquation(
        intercept=intercept,
        terms=[MultinomialTerm(locus=l, effect_allele=a, coefficient=c) for (l, a), c in zip(EYE_LOCI, coefficients)],
    )


EYE = MultinomialModel(
    reference_class="blue",
    equations={name: _equation(EYE_INTERCEPTS[name], EYE_COEFFICIENTS[name]) for name in ("intermediate", "brown")},
)
HAIR = MultinomialModel(
    reference_class="blond",
    equations={
        "brown": MultinomialEquation(intercept=-1.2275),
        "red": MultinomialEquation(intercept=-5.9653),
        "black": MultinomialEquation(intercept=-2.972),
    },
)
SHADE = MultinomialModel(reference_class="light", equations={"dark": MultinomialEquation(intercept=-2.92672)})

ZERO = {key: 0 for key in EYE_LOCI}


class TestPublishedPredictions:
    def test_eye_all_zero_matches_the_workbook(self) -> None:
        p = evaluate_multinomial(EYE, ZERO).probabilities
        assert p is not None
        assert p["intermediate"] == pytest.approx(0.080703, abs=5e-7)
        assert p["brown"] == pytest.approx(0.061142, abs=5e-7)
        # The README prints blue as 0.858156, but these intercepts give 0.85815516, and
        # so does 1 - 0.080703 - 0.061142 = 0.858155: the printed sixth digit is the
        # workbook's rounding, 8.4e-7 off, so blue is held to 1e-6.
        assert p["blue"] == pytest.approx(0.858156, abs=1e-6)

    def test_hair_all_zero_matches_the_workbook(self) -> None:
        p = evaluate_multinomial(HAIR, {}).probabilities
        assert p == pytest.approx(
            {"blond": 0.742506, "brown": 0.217572, "red": 0.001905, "black": 0.038017}, abs=5e-7
        )

    def test_shade_is_the_logistic_of_its_one_equation(self) -> None:
        p = evaluate_multinomial(SHADE, {}).probabilities
        assert p == pytest.approx({"light": 0.949152, "dark": 0.050848}, abs=5e-7)
        assert p["dark"] == pytest.approx(1.0 / (1.0 + math.exp(2.92672)), rel=1e-15)


class TestCoefficients:
    def test_one_genotype_by_hand(self) -> None:
        dosages = dict(ZERO) | {("rs12913832", "A"): 2, ("rs16891982", "C"): 1}
        eta_int = -2.3640093 + 2 * 3.1627512 + 0.5304902
        eta_brown = -2.6415884 + 2 * 5.412669 + 1.464204
        total = 1 + math.exp(eta_int) + math.exp(eta_brown)
        prediction = evaluate_multinomial(EYE, dosages)
        assert prediction.linear_predictors == pytest.approx(
            {"blue": 0.0, "intermediate": eta_int, "brown": eta_brown}, rel=1e-15
        )
        assert prediction.probabilities == pytest.approx(
            {"blue": 1 / total, "intermediate": math.exp(eta_int) / total, "brown": math.exp(eta_brown) / total},
            rel=1e-12,
        )

    def test_another_reference_class_gives_the_same_probabilities(self) -> None:
        """Re-expressed against brown, the eye model predicts the same for every genotype."""
        brown, inter = EYE.equations["brown"], EYE.equations["intermediate"]
        against_brown = MultinomialModel(
            reference_class="brown",
            equations={
                "blue": _equation(-brown.intercept, [-t.coefficient for t in brown.terms]),
                "intermediate": _equation(
                    inter.intercept - brown.intercept,
                    [a.coefficient - b.coefficient for a, b in zip(inter.terms, brown.terms)],
                ),
            },
        )
        for copies in itertools.product((0, 1, 2), repeat=len(EYE_LOCI)):
            dosages = dict(zip(EYE_LOCI, copies))
            ours = evaluate_multinomial(EYE, dosages).probabilities
            theirs = evaluate_multinomial(against_brown, dosages).probabilities
            assert ours is not None and theirs is not None
            assert ours == pytest.approx(theirs, abs=1e-12), copies
            assert math.fsum(ours.values()) == pytest.approx(1.0, abs=1e-15)

    def test_a_large_predictor_does_not_overflow(self) -> None:
        model = MultinomialModel(
            reference_class="a",
            equations={"b": MultinomialEquation(intercept=800.0), "c": MultinomialEquation(intercept=799.0)},
        )
        p = evaluate_multinomial(model, {}).probabilities
        assert p is not None
        assert p["b"] == pytest.approx(1 / (1 + math.exp(-1)), rel=1e-12)
        assert p["c"] == pytest.approx(math.exp(-1) / (1 + math.exp(-1)), rel=1e-12)
        assert p["a"] == 0.0  # e^-800 is below the smallest float, not an error
        assert math.fsum(p.values()) == pytest.approx(1.0, abs=1e-15)


class TestEveryTermIsRequired:
    def test_one_missing_genotype_withholds_every_number(self) -> None:
        dosages = dict(ZERO) | {("rs1393350", "A"): None}
        prediction = evaluate_multinomial(EYE, dosages)
        assert prediction.complete is False
        assert prediction.probabilities is None
        assert prediction.linear_predictors is None
        assert prediction.missing_terms == [("rs1393350", "A")]

    def test_an_absent_key_is_missing_too(self) -> None:
        dosages = {key: 0 for key in EYE_LOCI[:4]}
        assert evaluate_multinomial(EYE, dosages).missing_terms == EYE_LOCI[4:]

    @pytest.mark.parametrize("dosage", [0.5, -1, 3, math.nan, math.inf])
    def test_a_dosage_that_is_not_a_whole_copy_count_is_refused(self, dosage: float) -> None:
        with pytest.raises(ValueError, match="whole copy count"):
            evaluate_multinomial(EYE, dict(ZERO) | {("rs12913832", "A"): dosage})


class TestModelShape:
    def test_the_intercept_is_required(self) -> None:
        with pytest.raises(ValidationError):
            MultinomialEquation(terms=[])  # type: ignore[call-arg]

    def test_the_reference_class_has_no_equation(self) -> None:
        with pytest.raises(ValidationError, match="reference class"):
            MultinomialModel(reference_class="blue", equations={"blue": MultinomialEquation(intercept=0.0)})

    def test_a_model_needs_a_second_class(self) -> None:
        with pytest.raises(ValidationError, match="at least one class"):
            MultinomialModel(reference_class="blue", equations={})

    def test_a_term_twice_in_one_equation_is_refused(self) -> None:
        term = MultinomialTerm(locus="rs1", effect_allele="A", coefficient=1.0)
        with pytest.raises(ValidationError, match="twice"):
            MultinomialEquation(intercept=0.0, terms=[term, term])

    def test_a_non_finite_coefficient_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="not finite"):
            MultinomialEquation(
                intercept=0.0, terms=[MultinomialTerm(locus="rs1", effect_allele="A", coefficient=math.inf)]
            )

    def test_classes_put_the_reference_first(self) -> None:
        assert EYE.classes == ["blue", "intermediate", "brown"]
        assert EYE.term_keys == EYE_LOCI
