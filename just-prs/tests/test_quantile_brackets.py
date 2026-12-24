"""A7: a score placed among published quantiles, empirically, and published
statistics labelled as published (docs/module-consumer-plan.md, A7).

The expected brackets are worked out by hand from Q(p) = inf{x : F(x) >= p}: a
level whose quantile lies below the score bounds the percentile from below, a
level whose quantile lies above bounds it from above, and a score equal to a
quantile sits anywhere between its neighbours.
"""

from __future__ import annotations

import math

import pytest

from just_prs.models import PercentileMethod
from just_prs.prs_catalog import PRSCatalog
from just_prs.quantile_bracket import quantile_bracket

# Quartiles of a published score: q5 = -2, q25 = -1, q50 = 0, q75 = 1, q95 = 2.
QUARTILES = [(0.05, -2.0), (0.25, -1.0), (0.5, 0.0), (0.75, 1.0), (0.95, 2.0)]
# A discrete score of a few loci: the 25th, 50th and 75th percentiles share one value.
DISCRETE = [(0.05, 0.0), (0.25, 1.0), (0.5, 1.0), (0.75, 1.0), (0.95, 2.0)]


class TestQuantileBracket:
    def test_between_two_quantiles(self) -> None:
        b = quantile_bracket(0.4, QUARTILES)
        assert (b.lower, b.upper) == (50.0, 75.0)
        assert (b.tied_lower, b.tied_upper) == (None, None)
        assert not b.open_tail

    def test_exact_hit_is_bounded_by_its_neighbours(self) -> None:
        b = quantile_bracket(0.0, QUARTILES)
        assert (b.lower, b.upper) == (25.0, 75.0)
        assert (b.tied_lower, b.tied_upper) == (50.0, 50.0)

    def test_tie_spans_every_level_it_equals(self) -> None:
        b = quantile_bracket(1.0, DISCRETE)
        assert (b.lower, b.upper) == (5.0, 95.0)
        assert (b.tied_lower, b.tied_upper) == (25.0, 75.0)

    def test_open_lower_tail(self) -> None:
        b = quantile_bracket(-5.0, QUARTILES)
        assert (b.lower, b.upper) == (0.0, 5.0)
        assert b.open_tail

    def test_open_upper_tail(self) -> None:
        b = quantile_bracket(5.0, QUARTILES)
        assert (b.lower, b.upper) == (95.0, 100.0)
        assert b.open_tail

    def test_tie_at_the_lowest_quantile_opens_the_lower_tail(self) -> None:
        b = quantile_bracket(0.0, DISCRETE)
        assert (b.lower, b.upper) == (0.0, 25.0)
        assert (b.tied_lower, b.tied_upper) == (5.0, 5.0)

    def test_input_order_does_not_matter(self) -> None:
        assert quantile_bracket(0.4, list(reversed(QUARTILES))) == quantile_bracket(0.4, QUARTILES)

    def test_bracket_holds_the_empirical_rank_of_a_real_sample(self) -> None:
        """For any sample, the fraction below and the fraction at-or-below a score
        both lie inside its bracket when the quantiles come from that sample."""
        sample = sorted([0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 6, 6, 7, 9, 9, 9, 12])
        n = len(sample)
        levels = [0.1, 0.25, 0.5, 0.75, 0.9]
        quantiles = [(p, float(sample[math.ceil(p * n) - 1])) for p in levels]  # inf{x: F(x) >= p}
        for score in range(-1, 14):
            b = quantile_bracket(score, quantiles)
            below = sum(x < score for x in sample) / n * 100
            at_or_below = sum(x <= score for x in sample) / n * 100
            assert b.lower <= below <= at_or_below <= b.upper, (score, b, below, at_or_below)

    @pytest.mark.parametrize(
        ("quantiles", "message"),
        [
            ([(0.25, 1.0), (0.5, 0.5)], "decrease"),
            ([(0.5, 1.0), (0.5, 2.0)], "published twice"),
            ([(1.5, 1.0)], "outside"),
            ([(0.5, math.nan)], "not finite"),
            ([], "no published quantiles"),
        ],
    )
    def test_invalid_sets_are_refused(self, quantiles: list[tuple[float, float]], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            quantile_bracket(0.0, quantiles)

    def test_non_finite_score_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not finite"):
            quantile_bracket(math.inf, QUARTILES)


class TestPercentileFullPublished:
    """Network-free: passing statistics or quantiles skips every catalog lookup."""

    def test_quantiles_give_a_bracket_and_no_point(self) -> None:
        pr = PRSCatalog().percentile_full(0.4, "PGSX", quantiles=QUARTILES)
        assert pr.method == PercentileMethod.PUBLISHED_QUANTILES == "published_quantiles"
        assert pr.percentile is None
        assert (pr.percentile_lower, pr.percentile_upper) == (50.0, 75.0)
        assert pr.z_score is None
        assert pr.reliable is True
        assert pr.ancestry is None and pr.panel is None

    def test_quantiles_with_a_published_mean_and_sd_keep_the_z_score(self) -> None:
        pr = PRSCatalog().percentile_full(0.4, "PGSX", mean=0.0, std=2.0, quantiles=QUARTILES)
        assert pr.method == "published_quantiles"
        assert pr.z_score == pytest.approx(0.2)
        assert pr.percentile is None
        assert (pr.percentile_lower, pr.percentile_upper) == (50.0, 75.0)

    def test_published_mean_and_sd_are_labelled_published(self) -> None:
        pr = PRSCatalog().percentile_full(3.0, "PGSX", mean=1.0, std=2.0)
        assert pr.method == "published_statistics"
        assert pr.z_score == pytest.approx(1.0)
        assert pr.percentile is not None
        assert pr.percentile_lower is None and pr.percentile_upper is None

    def test_a_basis_outside_the_two_is_refused(self) -> None:
        with pytest.raises(ValueError, match="statistics_basis"):
            PRSCatalog().percentile_full(3.0, "PGSX", mean=1.0, std=2.0, statistics_basis="reference_panel")

    @pytest.mark.parametrize("kwargs", [{"mean": 1.0, "std": 2.0}, {"quantiles": QUARTILES}])
    def test_a_partial_sum_gets_no_published_reference(self, kwargs: dict) -> None:
        pr = PRSCatalog().percentile_full(3.0, "PGSX", weight_mass_coverage=0.97, **kwargs)
        assert pr.percentile is None
        assert pr.percentile_lower is None and pr.percentile_upper is None
        assert pr.z_score is None
        assert pr.reliable is False
        assert "withheld" in pr.caveat

    @pytest.mark.parametrize("kwargs", [{"mean": 1.0, "std": 2.0}, {"quantiles": QUARTILES}])
    def test_full_coverage_keeps_it_within_float_tolerance(self, kwargs: dict) -> None:
        pr = PRSCatalog().percentile_full(3.0, "PGSX", weight_mass_coverage=1.0 - 1e-12, **kwargs)
        assert pr.reliable is True
        assert pr.percentile is not None or pr.percentile_lower is not None

    def test_theoretical_basis_keeps_the_old_low_coverage_flag(self) -> None:
        pr = PRSCatalog().percentile_full(
            3.0, "PGSX", mean=1.0, std=2.0, weight_mass_coverage=0.97, statistics_basis="theoretical",
        )
        assert pr.method == "theoretical"
        assert pr.percentile is not None
        assert pr.reliable is True
