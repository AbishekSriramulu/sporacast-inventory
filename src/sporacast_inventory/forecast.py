"""Choose one recipe from historical replays and return dated protection forecasts."""

from dataclasses import dataclass
from operator import index

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ._calibration import calibrate
from ._features import prepare
from ._models import augment, fit
from ._size import design, fit_size
from .automatic import Decision, Policy, select_recipe


@dataclass(frozen=True)
class InventoryForecast:
    """Rows represent as-issued forecasts. Quantities are in the original sales units."""

    decision: Decision
    policy: Policy
    ids: tuple[str, ...]
    dates: pd.DatetimeIndex
    forecasts: np.ndarray
    first_issue: int
    opening: int
    freeze: int

    @property
    def last(self):
        return self.forecasts[-1].copy()

    def targets(self, review, lead, level):
        """Return order-up-to levels by date and product. Subtract inventory position downstream."""
        if not any(r == review and l == lead for r, l, _ in self.policy.cases):
            raise ValueError("Review and lead time must match a declared case")
        z = self.forecasts[
            :,
            self.policy.lengths.index(review + lead),
            :,
            self.policy.levels.index(level),
        ]
        if self.policy.integer:
            z = np.ceil(z)
        return pd.DataFrame(z.copy(), index=self.dates, columns=self.ids)

    def recipe(self):
        """Return the selected recipe and input contract as a JSON-ready record."""
        d = self.decision
        return {
            "model": d.recipe,
            "history": "expanding",
            "providers": ["chronos3", "ciproto"],
            "first_issue": self.first_issue,
            "choose_at": d.cutoff,
            "opening": self.opening,
            "freeze": self.freeze,
            "comparison_blocks": d.blocks,
            "selection_loss_interval_pct": d.interval,
            "levels": self.policy.levels,
            "cases": self.policy.cases,
            "integer": self.policy.integer,
            "costs": self.policy.costs,
            "service": self.policy.service,
        }


def _schedule(data, policy, first_issue, choose_at, opening, freeze):
    first = data.start if first_issue is None else index(first_issue)
    cut = len(data.sales) if choose_at is None else index(choose_at)
    start = cut if opening is None else index(opening)
    until = start if freeze is None else index(freeze)
    if not data.start <= first <= cut <= start <= until <= len(data.sales):
        raise ValueError(
            f"Require {data.start} <= first_issue <= choose_at <= opening <= freeze <= history length"
        )
    if first_issue is None:
        from math import lcm

        cycle = lcm(*(r for r, _, _ in policy.cases))
        first = min(cut, first + (start - first) % cycle)
    if any((start - first) % r for r, _, _ in policy.cases) and first < cut:
        raise ValueError("Historical and opening reviews must have the same phase")
    return first, cut, start, until


def _compose(data, policy, schedule, predict):
    first, cut, start, until = schedule
    roles = ["joint", "separate", "direct", "residual"]
    if policy.integer and policy.costs is not None:
        roles.append("size")
    incumbent = "size" if "size" in roles else "joint"
    y = data.sales
    before = {}
    streams = {}
    for role in roles:
        q = predict(role, first, cut)
        streams[role] = q
        before[role] = calibrate(y[:cut], q, first, cut, policy) if len(q) else q.copy()
    decision = select_recipe(
        y[:cut],
        before,
        policy=policy,
        first_issue=first,
        issue=cut,
        incumbent=incumbent,
    )
    key = decision.recipe
    q = np.concatenate([streams[key], predict(key, cut, len(y) + 1)])
    adjusted = calibrate(y, q, first, until, policy)
    if not np.array_equal(adjusted[: cut - first], before[key]):
        raise RuntimeError("An earlier forecast changed after selection")
    out = np.stack([decision.issue({key: z}) for z in adjusted[start - first :]])
    return InventoryForecast(
        decision, policy, data.ids, data.dates[start:], out, first, start, until
    )


def forecast_inventory(
    sales,
    *,
    policy: Policy,
    freq,
    providers,
    horizon=None,
    static=(),
    choose_at=None,
    opening=None,
    freeze=None,
    first_issue=None,
    workers=1,
):
    """Fit on a complete long-format panel through the last closed period.

    Forecasts include one issue after the supplied sales. Indices are zero-based.
    An issue at t uses observations [0,t). At each issue providers receive only
    the preceding sales, requested horizon, first target date and static fields.
    All operational choices are based on the policy and earlier observations.
    """
    if not isinstance(policy, Policy) or len(policy.levels) < 2:
        raise ValueError("Supply a Policy with at least two increasing service levels")
    if index(workers) < 1:
        raise ValueError("workers must be a positive integer")
    h = max(policy.lengths) if horizon is None else index(horizon)
    data = prepare(sales, policy, freq, h, static, providers)
    schedule = _schedule(data, policy, first_issue, choose_at, opening, freeze)
    shape = (0, len(policy.lengths), len(data.ids), len(policy.levels))
    size = design(data, policy) if policy.integer and policy.costs is not None else None
    with Parallel(n_jobs=workers, prefer="processes", batch_size=1) as run:
        base = []

        def predict(role, begin, end):
            if end == begin:
                return np.empty(shape)
            if role == "size":
                return np.stack(
                    run(
                        delayed(fit_size)(data, policy, t, size)
                        for t in range(begin, end)
                    )
                )
            if role == "separate":
                return np.stack(
                    run(delayed(fit)(data, policy, t, role) for t in range(begin, end))
                )
            if len(base) + 1 < end:
                base.extend(
                    run(
                        delayed(fit)(data, policy, t, "joint")
                        for t in range(len(base) + 1, end)
                    )
                )
            if role == "joint":
                return np.stack(base[begin - 1 : end - 1])
            features = augment(data, policy, np.stack(base[: end - 1]))
            return np.stack(
                run(
                    delayed(fit)(data, policy, t, role, features)
                    for t in range(begin, end)
                )
            )

        return _compose(data, policy, schedule, predict)
