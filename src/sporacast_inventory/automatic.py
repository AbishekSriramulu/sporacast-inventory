"""Choose one whole protection forecast using only completed inventory replays."""

from collections.abc import Mapping
from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass(frozen=True)
class Policy:
    """Cases are (review, lead, shelf life) in periods. None means no expiry.

    Optional costs are holding per period, unmet demand and expiry per unit.
    A priced policy needs the service probability for the comparison.
    """

    cases: tuple[tuple[int, int, int | None], ...]
    levels: tuple[float, ...]
    integer: bool = False
    costs: tuple[float, float, float] | None = None
    service: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "levels", tuple(float(p) for p in self.levels))
        object.__setattr__(self, "cases", tuple(tuple(case) for case in self.cases))
        if self.costs is not None:
            object.__setattr__(self, "costs", tuple(float(x) for x in self.costs))
        if not self.cases or any(
            index(r) < 1 or index(l) < 1 or (b is not None and index(b) < 1)
            for r, l, b in self.cases
        ):
            raise ValueError("Positive review, lead and lifetime required")
        if len(set(self.cases)) != len(self.cases):
            raise ValueError("Scenarios must be unique")
        if (
            not self.levels
            or any(not 0 < p < 1 for p in self.levels)
            or any(np.diff(self.levels) <= 0)
        ):
            raise ValueError("Use increasing service probabilities")
        if self.costs is not None:
            if (
                len(self.costs) != 3
                or not np.isfinite(self.costs).all()
                or min(self.costs) < 0
                or self.service not in self.levels
            ):
                raise ValueError(
                    "Supply nonnegative costs and a service level on the grid"
                )
        elif self.service is not None or len(self.levels) < 2:
            raise ValueError(
                "Unpriced selection requires a service grid without a fixed service"
            )

    @property
    def lengths(self):
        return tuple(sorted({r + l for r, l, _ in self.cases}))


def _quantities(x, shape):
    z = np.asarray(x, dtype=float)
    if z.shape != shape or not np.isfinite(z).all() or z.min(initial=0) < 0:
        raise ValueError("Expected a complete nonnegative grid")
    if any(np.any(np.diff(z, axis=i) < -1.0e-8) for i in (-3, -1)):
        raise ValueError("Quantities must be ordered across lengths and service levels")
    return z


@dataclass(frozen=True)
class Decision:
    recipe: str
    incumbent: str
    cutoff: int
    shape: tuple[int, int, int]
    reason: str
    scores: Mapping[str, float]
    interval: tuple[float, float] | None
    blocks: int
    wins: Mapping[str, int]

    def issue(self, forecasts):
        """Return the whole selected grid for one origin in physical units."""
        return _quantities(forecasts[self.recipe], self.shape).copy()


def _case(sales, targets, review, lead, life, rates, warm, policy):
    # First receive and expire, then order against stock position, then sell FIFO.
    stock = np.zeros(targets.shape[1:])
    due = [stock.copy() for _ in range(lead)]
    shelf = []
    held = np.zeros_like(stock)
    missing = np.zeros_like(stock)
    costs = []
    for t, truth in enumerate(sales):
        waste = shelf.pop(0) if life is not None and len(shelf) == life else 0.0
        stock = stock - waste
        arrival = due.pop(0)
        if life is None:
            stock = stock + arrival
        else:
            shelf.append(arrival)
            stock = sum(shelf)
        if t % review == 0:
            order = np.maximum(targets[t] - stock - sum(due), 0.0)
        else:
            order = np.zeros_like(stock)
        due.append(order)
        shortage = np.maximum(truth[:, None] - stock, 0.0)
        stock = np.maximum(stock - truth[:, None], 0.0)
        if life is not None:
            demand = truth[:, None]
            for lot in shelf:
                served = np.minimum(lot, demand)
                lot -= served
                demand = demand - served
        if t >= warm:
            held += stock
            missing += shortage
            if policy.costs is not None:
                h, s, w = policy.costs
                j = policy.levels.index(policy.service)
                costs.append((h * stock + s * shortage + w * waste)[:, j].sum())
    if policy.costs is not None:
        return np.asarray(costs)
    ok = rates > 0
    days = (held[ok] / rates[ok, None]).mean(axis=0) / (len(sales) - warm)
    return np.column_stack((100 * missing.sum(axis=0) / sales[warm:].sum(), days))


def _integral(curve, lo, hi):
    x, y = curve[::-1].T
    knots = np.unique(np.clip(x, lo, hi))
    mid = (knots[1:] + knots[:-1]) * 0.5
    return float(np.sum(np.diff(knots) * np.interp(mid, x, y)) / (hi - lo))


def select_recipe(
    history, forecasts, *, policy: Policy, first_issue: int, issue: int, incumbent=None
):
    """Select one recipe for the next deployment. No future rows enter the decision.

    Supply as-issued forecast arrays with axes origin, protection length, item
    and service level. Lengths follow policy.lengths. The first row is dated
    first_issue. The exclusive cutoff issue is at or before the opening order.
    """
    first, stop = index(first_issue), index(issue)
    if not 0 < first <= stop <= len(history) or not forecasts:
        raise ValueError("Require a valid historical interval and at least one recipe")
    y = np.asarray(history[:stop], dtype=float)
    if y.ndim != 2 or y.shape[1] == 0 or not np.isfinite(y).all() or np.min(y) < 0:
        raise ValueError("Inventory replay needs finite nonnegative historical sales")
    priced = policy.costs is not None
    if incumbent is None:
        incumbent = (
            "size" if priced and policy.integer and "size" in forecasts else "joint"
        )
    if incumbent not in forecasts:
        raise ValueError("Missing incumbent forecast")
    n = stop - first
    shape = (len(policy.lengths), y.shape[1], len(policy.levels))
    grids = {k: _quantities(x[:n], (n, *shape)) for k, x in forecasts.items()}
    longest = max(policy.lengths)
    blocks = max(0, n // longest - 1)
    warm = n - blocks * longest
    scores = {}
    wins = {}
    interval = None

    def decision(name, reason):
        return Decision(
            name, incumbent, stop, shape, reason, scores, interval, blocks, wins
        )

    if blocks < 2:
        return decision(incumbent, "insufficient complete blocks")
    prior = y[: first + warm]
    rate = prior.sum(axis=0) / (len(prior) - np.argmax(prior > 0, axis=0))
    if not priced and (not np.any(rate) or y[first + warm :].sum() == 0):
        return decision(incumbent, "no positive demand for stock comparison")
    replay = {}
    for name, grid in grids.items():
        values = np.ceil(grid) if policy.integer else grid
        replay[name] = np.mean(
            [
                _case(
                    y[first:],
                    values[:, policy.lengths.index(r + l)],
                    r,
                    l,
                    life,
                    rate,
                    warm,
                    policy,
                )
                for r, l, life in policy.cases
            ],
            axis=0,
        )
    if priced:
        base = replay[incumbent].reshape(blocks, longest).sum(1)
        for k, cost in replay.items():
            scores[k] = float(cost.sum())
            wins[k] = int(np.sum(cost.reshape(blocks, longest).sum(1) < base))
        eligible = [k for k in scores if wins[k] > blocks / 2]
    else:
        curves = {k: g for k, g in replay.items() if np.all(np.diff(g[:, 0]) < 0)}
        if incumbent not in curves:
            return decision(incumbent, "incumbent lacks a decreasing curve")
        lo = float(max(g[-1, 0] for g in curves.values()))
        hi = float(min(g[0, 0] for g in curves.values()))
        if hi <= lo:
            return decision(incumbent, "no common achieved loss")
        interval = (lo, hi)
        scores = {k: _integral(g, lo, hi) for k, g in curves.items()}
        eligible = list(scores)
    better = [
        k
        for k in eligible
        if scores[k] < scores[incumbent]
        and not np.isclose(scores[k], scores[incumbent], rtol=1e-12, atol=1e-12)
    ]
    if not better:
        return decision(incumbent, "no supported improvement")
    best = min(better, key=scores.get)
    if any(
        k != best and np.isclose(scores[k], scores[best], rtol=1e-12, atol=1e-12)
        for k in better
    ):
        return decision(incumbent, "tied alternatives")
    return decision(best, "earlier cost" if priced else "earlier stock at matched loss")
