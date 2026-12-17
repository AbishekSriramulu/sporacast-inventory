"""Protection totals with a positive-size profile for priced integer demand."""

import numpy as np

from ._models import importance, quantile_tree
from ._statistics import (
    evidence,
    limits,
    min_child_rows,
    training_targets,
    weighted_quantile,
)


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def seasonal_features(sales, protection, period, scale):
    """Calculate prior same-phase and preceding window totals for closed cycles."""
    t, n = sales.shape
    if period <= 1 or protection > period or t - period < protection:
        return np.full((n, 5), np.nan)
    activity = np.flatnonzero((sales > 0).any(axis=1))
    first = int(activity[0]) if len(activity) else t
    usable = [
        i
        for i in range(t - period, first + protection - 1, -period)
        if i + protection <= t
    ]
    if not usable:
        return np.full((n, 5), np.nan)
    same = np.stack([sales[i : i + protection].sum(axis=0) for i in usable])
    preceding = np.stack([sales[i - protection : i].sum(axis=0) for i in usable])
    cycle_total = same.mean(axis=0)
    previous_total = preceding.mean(axis=0)
    volume_shift = ratio(cycle_total.sum(), previous_total.sum())
    local_shift = (
        ratio(cycle_total, previous_total) if len(usable) > 1 else np.full(n, np.nan)
    )
    return np.column_stack(
        [
            cycle_total / (protection * scale),
            previous_total / (protection * scale),
            local_shift,
            np.broadcast_to(volume_shift, n),
            np.full(n, len(usable)),
        ]
    )


def quantile_curve(size, weight, levels):
    order = np.argsort(size, kind="stable")
    size, weight = size[order], weight[order]
    unique, start = np.unique(size, return_index=True)
    failures = np.add.reduceat(weight, start)
    risk = np.cumsum(weight[::-1])[::-1][start]
    cumulative = 1.0 - np.cumprod(1.0 - np.clip(failures / risk, 0.0, 1.0))
    index = np.searchsorted(cumulative + 1.0e-12, levels)
    if index.max() >= len(unique):
        raise ArithmeticError("Unreachable weighted quantile")
    return unique[index]


def positive_quantiles(sales, levels, strength):
    """Partially pool positive sales relative to each product's geometric center."""
    exact = sales > 0
    log_size = np.log(sales, where=exact, out=np.zeros_like(sales))
    size = log_size[exact]
    out = np.full((sales.shape[1], len(levels)), np.nan)
    if not len(size):
        return out
    count = exact.sum(0)
    center = ((log_size * exact).sum(0) + size.mean()) / (count + 1)
    residual = (log_size - center)[exact]
    cells = int(np.ceil(2 / (1.0 - levels.max())))
    pooled = np.quantile(residual, (np.arange(cells) + 0.5) / cells)
    prior = np.full(cells, strength / cells)
    for j in range(len(count)):
        values = log_size[exact[:, j], j]
        out[j] = np.exp(
            quantile_curve(
                np.r_[pooled + center[j], values],
                np.r_[prior, np.ones(len(values))],
                levels,
            )
        )
    return out


def design(data, policy):
    nominal = data.profile["support"]["nominal_calendar_period"] or 1
    period = max(nominal, data.profile["period"])
    h = data.horizon
    span = max(h, *data.profile["windows"], period)
    levels = np.unique(np.r_[0.5, policy.levels])
    prof = []
    seasons = {k: [] for k in policy.lengths}
    for t in range(1, len(data.sales) + 1):
        width = span if t >= data.start else max(nominal, h)
        hist = data.sales[max(0, t - width) : t]
        scale = data.rms[t - 1]
        size = positive_quantiles(hist, levels, h)
        freq = ((hist > 0).sum(0) + 0.5) / (len(hist) + 1.0)
        prof.append(
            np.column_stack((size / scale[:, None], freq, np.zeros(len(scale))))
        )
        for k in policy.lengths:
            seasons[k].append(
                seasonal_features(
                    data.sales[:t], k, period if t >= data.start else nominal, scale
                )
            )
    return {
        k: np.concatenate(
            (data.normalized[k], np.stack(seasons[k]), np.stack(prof)), axis=-1
        )
        for k in policy.lengths
    }


def fit_size(data, policy, t, features):
    y = data.sales[:t]
    w = importance(y)
    h = max(policy.lengths)
    n, _ = evidence(w, np.ones((t - 1, len(w))), h, 1, t)
    caps = limits(n, policy.levels)
    adjust = policy.integer and np.allclose(y, np.rint(y), rtol=0, atol=1e-9)
    predicted = []
    for k in policy.lengths:
        count = t - k
        totals = training_targets(y, 1, k).ravel()
        train = features[k][:count].reshape(len(totals), -1)
        probe = features[k][t - 1]
        mass = np.tile(w, count)
        scaled = (totals - (0.5 if adjust else 0.0)) / data.rms[:count].ravel()
        target = np.sign(scaled) * np.log1p(np.abs(scaled))
        result = []
        for p, b in zip(policy.levels, caps):
            if (
                b < 2
                or len(target) < 2 * min_child_rows(len(target))
                or np.ptp(totals) == 0
            ):
                column = np.full(
                    len(w), weighted_quantile(target, mass, np.array([p]))[0]
                )
            else:
                tree = quantile_tree(train, target, mass, p, n, b, size=True)
                column = tree.predict(probe, num_threads=1)
            result.append(column)
        q = np.expm1(np.maximum(np.column_stack(result), 0)) * data.rms[t - 1, :, None]
        predicted.append(np.sort(q, axis=-1))
    return np.maximum.accumulate(np.stack(predicted), axis=0)
