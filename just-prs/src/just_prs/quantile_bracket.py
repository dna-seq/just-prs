"""Place a score among published quantiles, empirically (A7).

A module (just-dna-format ``score_references.csv``) can publish quantiles of a
model's score distribution: rows ``statistic = quantile`` with a probability
``level`` in [0, 1] and a ``value`` in score units. A normal CDF over a mean and
SD would invent a shape the publication never stated, so a score is placed in a
**bracket** between the published levels instead, never interpolated.

The quantile is read as the left-continuous inverse of the population CDF ``F``:
``Q(p) = inf{x : F(x) >= p}``. Then, for a score ``s``:

* every published level whose quantile lies **below** ``s`` is at most ``F(s-)``,
  so the bracket's lower bound is the highest such level (0 when none is: the
  open lower tail);
* every published level whose quantile lies **above** ``s`` is more than
  ``F(s)``, so the upper bound is the lowest such level (1 when none is: the open
  upper tail);
* a score **equal** to one or more quantiles (ties: a discrete score of a few
  loci often lands exactly on one) sits anywhere between ``F(s-)`` and ``F(s)``,
  which only the neighbouring levels bound. The tied levels are reported apart:
  the person's position covers at least them.

The bracket therefore holds every rank a person with that score can have in the
published population, whatever the distribution's shape, and nothing narrower is
claimed. Pure logic: no I/O, no catalog.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from pydantic import BaseModel, Field


class QuantileBracket(BaseModel):
    """Where a score lies among published quantiles, in percent (0-100)."""

    lower: float = Field(description="Lowest percentile the score can hold (0-100)")
    upper: float = Field(description="Highest percentile the score can hold (0-100)")
    tied_lower: float | None = Field(
        default=None, description="Lowest published level the score equals, if any (0-100)"
    )
    tied_upper: float | None = Field(
        default=None, description="Highest published level the score equals, if any (0-100)"
    )

    @property
    def open_tail(self) -> bool:
        """Whether the score lies beyond the lowest or the highest published quantile."""
        return self.lower == 0.0 or self.upper == 100.0


def _validated_points(quantiles: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Published ``(level, value)`` pairs, checked and ordered by level.

    Refuses a level outside [0, 1], a non-finite value, one level published with
    two values, and a set whose values decrease as the level rises: such a set is
    not a quantile function, and sorting it into one would hide the error.
    """
    by_level: dict[float, float] = {}
    for level, value in quantiles:
        level, value = float(level), float(value)
        if not 0.0 <= level <= 1.0:
            raise ValueError(f"quantile level {level} is outside [0, 1]")
        if not math.isfinite(value):
            raise ValueError(f"quantile value {value} at level {level} is not finite")
        if level in by_level and by_level[level] != value:
            raise ValueError(
                f"quantile level {level} is published twice, as {by_level[level]} and {value}"
            )
        by_level[level] = value
    if not by_level:
        raise ValueError("no published quantiles")
    points = sorted(by_level.items())
    for (low_level, low_value), (high_level, high_value) in zip(points, points[1:]):
        if high_value < low_value:
            raise ValueError(
                f"quantiles decrease: level {low_level} is {low_value} but level "
                f"{high_level} is {high_value}"
            )
    return points


def quantile_bracket(score: float, quantiles: Iterable[tuple[float, float]]) -> QuantileBracket:
    """Bracket ``score`` between published quantiles ``(level, value)``.

    ``level`` is a probability in [0, 1] (just-dna-format's ``level``); the bounds
    come back in percent. Raises ``ValueError`` for a non-finite score or an
    invalid quantile set (see :func:`_validated_points`).
    """
    score = float(score)
    if not math.isfinite(score):
        raise ValueError(f"score {score} is not finite")
    points = _validated_points(quantiles)
    below = [level for level, value in points if value < score]
    above = [level for level, value in points if value > score]
    tied = [level for level, value in points if value == score]
    return QuantileBracket(
        lower=(max(below) if below else 0.0) * 100.0,
        upper=(min(above) if above else 1.0) * 100.0,
        tied_lower=min(tied) * 100.0 if tied else None,
        tied_upper=max(tied) * 100.0 if tied else None,
    )
