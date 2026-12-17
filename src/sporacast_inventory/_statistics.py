"""Cumulative demand, seasonality, local variation and portfolio effects."""

from decimal import Decimal

import numpy as np


def seasonal(y, p, ks):
    ans = np.ones(len(ks))
    if not p or p < 2:
        return ans
    pos = np.flatnonzero(y.sum(axis=1) > 0)
    if not len(pos):
        return ans
    count = (len(y) - pos[0]) // p
    if count < 2:
        return ans
    volume = y[-p * count :].reshape(count, p, -1).sum(axis=2)
    volume = volume[volume.sum(axis=1) > 0]
    if len(volume) < 2:
        return ans
    normalized = volume / volume.mean(axis=1, keepdims=True)
    mean = normalized.mean(axis=0)
    noise = normalized.var(axis=0, ddof=1).mean() / len(volume)
    power = np.mean((mean - 1.0) ** 2)
    shrink = max(0.0, 1 - noise / power) if power > 0.0 else 0.0
    phase = 1.0 + shrink * (mean - 1.0)
    factor = np.array([phase[np.arange(k) % p].mean() for k in ks])
    # A phase with no observed sales cannot serve as a divisor.
    return np.where(factor > 0.0, factor, ans)


def profiles(y, period, minimum, h, ks, rms, factors):
    """All quantities are dated as of the end of y."""
    p = period or 1
    n = y.shape[1]
    mass = y.sum(axis=0)
    age = len(y) - np.argmax(y > 0, axis=0)
    rate = np.where(mass > 0, mass / age, rms)
    active = int(np.flatnonzero(y.sum(axis=1) > 0)[0])
    c = (len(y) - active) // p
    phase = np.ones(p)
    local = np.ones((p, n))
    prior = local.copy()
    last = y[-h:].mean(axis=0) / rate
    trend = last.copy()
    cv = np.zeros(n)
    cycle_ok = c >= max(2, minimum) and p > 1
    if cycle_ok:
        block = y[-c * p :].reshape(c, p, n)
        vol = block.mean(axis=1)
        available = vol > 0
        product_n = available.sum(axis=0)
        norm = np.divide(
            block,
            vol[:, None, :],
            out=np.zeros_like(block),
            where=available[:, None, :],
        )
        mean = norm.sum(axis=0) / np.maximum(product_n, 1)
        variance = (((norm - mean) ** 2) * available[:, None, :]).sum(
            axis=0
        ) / np.maximum(product_n - 1, 1)
        power = np.mean((mean - 1) ** 2, axis=0)
        noise = variance.mean(axis=0) / np.maximum(product_n, 1)
        reliability = np.where(
            product_n >= minimum,
            np.maximum(
                0, 1 - np.divide(noise, power, out=np.ones_like(power), where=power > 0)
            ),
            0,
        )
        local = 1 + reliability * (mean - 1)
        prior = block[-1] / rate
        trend = vol[-1] / rate
        cv = vol.std(axis=0) / rate
        overall = block.sum(axis=-1)
        overall = overall[overall.sum(axis=1) > 0]
        if len(overall) >= 2:
            a = overall / overall.mean(axis=1, keepdims=True)
            offset = a.mean(axis=0) - 1.0
            power = (offset**2).mean()
            uncertainty = a.var(axis=0, ddof=1).mean() / len(a)
            if power > 0.0:
                phase = 1.0 + max(0.0, 1.0 - uncertainty / power) * offset
    row = []

    def same(z):
        return np.full(n, z)

    for j, k in enumerate(ks):
        days = np.arange(k) % p
        angle = 2 * np.pi * ((len(y) + np.arange(k)) % p) / p
        row.append(
            np.column_stack(
                (
                    same(np.sin(angle).mean()),
                    same(np.cos(angle).mean()),
                    same(factors[j]),
                    same(phase[0]),
                    same(phase[days[-1]]),
                    local[days].mean(axis=0),
                    prior[days].mean(axis=0),
                    last,
                    trend,
                    cv,
                    rate / rms,
                    1.0 / np.sqrt(age),
                    same(c),
                    same(int(cycle_ok)),
                )
            )
        )
    return np.stack(row), rate


def paired(past, k):
    if (
        k < 1
        or past.ndim != 2
        or not len(past)
        or not np.isfinite(past).all()
        or np.any(past < 0)
    ):
        raise ValueError("Require dated nonnegative observations and positive duration")
    nt, n = past.shape
    start = nt % (2 * k)
    block = past[start:].reshape((nt - start) // (2 * k), 2, k, n).sum(axis=2)
    begin = np.where((past > 0).any(axis=0), (past > 0).argmax(axis=0), nt)
    valid = np.arange(start, nt, 2 * k)[:, None] >= begin
    return block.mean(axis=1), np.square(block[:, 1] - block[:, 0]) / 2, valid


def estimate(past, k, native):
    m, u, ok = paired(past, k)
    n = ok.sum(axis=0)
    if native.shape != n.shape or not np.all(np.isfinite(native) & (native > 0)):
        raise ValueError("A positive scale is required for each product")
    mean = (m * ok).sum(axis=0) / np.maximum(1, n)
    var = (u * ok).sum(axis=0) / np.maximum(1, n)
    use = (n >= 2) & (mean > 0) & (var > 0)
    fitted = native * k

    def summary(whole, local, valid, power, rel):
        return (
            whole,
            local,
            valid,
            np.column_stack(
                (
                    whole / fitted,
                    local / fitted,
                    n,
                    np.full_like(mean, power),
                    np.full_like(mean, rel),
                    valid,
                )
            ),
        )

    fallback = summary(fitted, fitted, np.zeros_like(use), 0.0, 0.0)
    if use.sum() < 3:
        return fallback
    x = np.log(mean[use])
    a = x - x.mean()
    if np.dot(a, a) <= np.finfo(float).eps * len(x):
        return fallback
    y = 0.5 * np.log(var[use])
    slope = np.clip(a @ (y - y.mean()) / (a @ a), 0.0, 1.0)
    valid = (n >= 1) & (mean > 0)
    base = fitted.copy()
    base[valid] = np.exp(y.mean() + slope * (np.log(mean[valid]) - x.mean()))
    base[valid] *= np.sqrt(np.mean(var[use] / np.square(base[use])))
    count = n // 2
    position = np.cumsum(ok, axis=0)
    values = u / np.square(base)
    lower = (values * (ok & (position <= count))).sum(axis=0)[use] / count[use]
    upper = (values * (ok & (position > n - count))).sum(axis=0)[use] / count[use]
    l = lower - lower.mean()
    r = upper - upper.mean()
    total = l @ l + r @ r
    ratio = np.clip(2 * (l @ r) / total, 0.0, 1.0) if total > 0 else 0.0
    reliability = 2 * ratio / (1 + ratio)
    smoothed = (1.0 - reliability) * np.square(base) + reliability * var
    local = np.where((n >= 2) & (smoothed > 0), np.sqrt(smoothed), base)
    if not np.isfinite(local).all() or np.any(local <= 0):
        raise ArithmeticError("Nonpositive effective scale")
    return summary(base, local, valid, slope, reliability)


def quadrature(s, e):
    probability = e / e.sum()
    m = probability @ s
    z = s - m
    v = probability @ (z * z)
    if len(s) < 3 or v <= np.finfo(float).eps * m**2:
        return None
    a = (probability @ z**3) / v
    far = (a + np.copysign(np.hypot(a, 2 * np.sqrt(v)), a)) / 2
    lo, hi = sorted([far, -v / far])
    nodes = np.clip(m + np.array([lo, hi]), s.min(), s.max())
    mass = np.array([hi, -lo]) / (hi - lo)
    if min(mass) <= 0 or min(nodes) <= 0:
        raise ArithmeticError("invalid positive integration rule")
    return float(m), float(v), nodes, mass


def sample(y, b, d, w, valid):
    if y.ndim != 2 or not all(t.shape == y.shape for t in (b, d, w, valid)):
        raise ValueError("unaligned inputs")
    if (
        (y < 0).any()
        or (d <= 0).any()
        or (w < 0).any()
        or not np.isfinite([y, b, d, w]).all()
    ):
        raise ValueError("invalid quantities")
    good = valid & (b > 0) & (w > 0)
    coeff = np.where(good, w / d, 0.0)
    E = (b * coeff).sum(axis=1)
    summed = (y * coeff).sum(axis=1)
    use = (good.sum(axis=1) >= 3) & (summed > 0) & (E > 0)
    active = use[:, None] & good
    shocks = summed[use] / E[use]
    nodes = quadrature(shocks, E[use]) if use.sum() >= 3 else None
    observed = (y - b) / d
    stats = [len(shocks), int(active.sum()) if nodes else 0, 0.0, 0.0]
    if nodes:
        m, v, s, p = nodes
        stats[2:] = [m, v**0.5]
    if nodes is None:
        return observed.ravel()[:, None], w.ravel()[:, None], stats
    factors = np.ones_like(E)
    factors[use] = shocks
    original = np.broadcast_to(y[..., None], (*b.shape, len(p)))
    replacement = np.where(
        active[..., None], original / factors[:, None, None] * s, original
    )
    z = (replacement - b[..., None]) / d[..., None]
    mass = w[..., None] * p
    delta = abs(np.sum(z * mass) - np.sum(observed * w))
    if delta > 1.0e-10 * max(1.0, np.sum(abs(observed) * w)):
        raise ArithmeticError("weighted total changed")
    return z.reshape(-1, len(p)), mass.reshape(-1, len(p)), stats


def shift(y, q, w, p):
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("invalid weights")
    active = w > 0
    if not np.any(active):
        return np.zeros(len(p))
    delta = y[active, None] - q[active]
    ix = np.argsort(delta, axis=0, kind="stable")
    c = np.cumsum(w[active][ix], axis=0, dtype=np.longdouble)
    rows = np.argmax(c >= (p - 64 * np.finfo(float).eps) * c[-1], axis=0)
    j = np.arange(len(p))
    return delta[ix[rows, j], j]


def evidence(importance, ratio, k, first, t):
    count = t - first - k + 1
    if count < 1 or count > len(ratio):
        raise ValueError("missing historical samples")
    starts = np.arange(count - 1, -1, -k)
    w = ratio[starts] * importance[None, :]
    if not np.all(np.isfinite(w) & (w >= 0)) or not w.any():
        raise ValueError("invalid loss weights")
    total = np.sum(w)
    return float(total * total / np.square(w).sum()), starts + first


def limits(n, levels):
    rare = np.array(
        [min(float(z), float(Decimal(1) - Decimal(str(z)))) for z in levels]
    )
    if len(rare) == 0 or not (np.isfinite(n) and n >= 0 and np.all(rare > 0)):
        raise ValueError("invalid probabilities")
    return np.minimum(31, np.floor(np.sqrt(n * rare)).astype(int))


def training_targets(history, first, protection):
    return np.lib.stride_tricks.sliding_window_view(
        history[first:], protection, axis=0
    ).sum(axis=-1)


def min_child_rows(total):
    """Match the minimum child support of the existing direct tree."""
    return max(5, min(128, total // 32))


def weighted_quantile(values, weights, levels):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = np.searchsorted(cumulative, levels * cumulative[-1], side="left")
    return values[order[np.minimum(index, len(order) - 1)]]


def increasing_horizon(values):
    """Equal-weight isotonic projection on the first axis via the min-max formula."""
    count = values.shape[0]
    cumulative = np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)])
    projected = []
    for index in range(count):
        minimums = []
        width = np.arange(1, count + 1).reshape((-1,) + (1,) * (values.ndim - 1))
        for start in range(index + 1):
            means = (cumulative[index + 1 :] - cumulative[start]) / width[
                index - start : count - start
            ]
            minimums.append(means.min(axis=0))
        projected.append(np.maximum.reduce(minimums))
    return np.stack(projected)


def factors(weights, n, p):
    if not (np.isfinite(weights).all() and weights.min() > 0 and n > 0 and 0 < p < 1):
        raise ValueError("invalid weights")
    minimum = max(1.0e-3, weights.sum() / (n * min(p, 1 - p)))
    divisor = 2.0 ** max(0, np.frexp(float(weights.astype("f").max()))[1])
    return float(minimum / divisor), divisor
