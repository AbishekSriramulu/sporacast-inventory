"""Describe the scope of a comparison without changing its forecasts."""

from dataclasses import dataclass
from math import isfinite

from .automatic import Decision


@dataclass(frozen=True)
class LossSupport:
    supported: tuple[float, ...]
    outside: tuple[float, ...]

    @property
    def complete(self):
        return not self.outside


def check_loss_support(decision: Decision, lost_sales_pct) -> LossSupport:
    """Which requested lost-sales percentages have common pre-opening evidence?

    Only applicable to comparisons of stock at equal lost sales. A priced
    decision or one without a common interval has no such evidence. This
    describes the selection period alone. It never revises the decision.
    """
    points = tuple(float(x) for x in lost_sales_pct)
    if not points or any(not isfinite(x) or not 0 <= x <= 100 for x in points):
        raise ValueError("Supply one or more lost-sales percentages between 0 and 100")
    if decision.interval is None:
        return LossSupport((), points)
    lo, hi = decision.interval
    return LossSupport(
        tuple(x for x in points if lo <= x <= hi),
        tuple(x for x in points if not lo <= x <= hi),
    )
