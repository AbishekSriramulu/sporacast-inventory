"""Calibrate perishable curves from previously issued, completely observed windows."""

import numpy as np
from scipy.stats import rankdata

from ._joint import _ordered as ordered


def directions(q, K):
    center = q.mean(-1)
    size = np.sqrt(center)
    a = size * np.sqrt(center.mean(axis=-1, keepdims=True))
    ref = np.zeros_like(center)
    for j, k in enumerate(K):
        ref[k:, j] = center[:-k, j]
    z = np.divide(center, ref, out=np.full_like(ref, np.nan), where=ref > 0)
    ok = np.isfinite(z) & (a > 0.0)
    n = ok.sum(axis=-1, keepdims=True)
    mask = ok & (n >= 3)
    x = np.where(
        mask,
        (rankdata(np.where(mask, z, np.inf), axis=-1, method="average") - 0.5)
        / n.clip(1),
        0.0,
    )
    w = a * mask
    mass = w.sum(axis=-1, keepdims=True)
    means = np.divide(
        (x * w).sum(axis=-1, keepdims=True),
        mass,
        out=np.zeros_like(mass),
        where=mass > 0,
    )
    movement = w * (x - means)
    movement = np.where(
        np.abs(movement) > 32 * np.finfo(float).eps * mass, movement, 0.0
    )
    return movement


def slope(residual, dirn, P):
    valid = dirn != 0
    if not valid.any():
        return 0.0
    x = dirn[valid]
    delta = residual[valid]
    z = (delta / x[:, None]).ravel()
    w = np.repeat(abs(x), len(P))
    order = np.argsort(z, kind="stable")
    target = (abs(x) * np.where(x > 0, P.sum(), len(P) - P.sum())).sum()
    # Equal total positive and negative direction gives the midpoint. Prefer the
    # first knot on a numerical plateau.
    total = np.cumsum(w[order].astype(np.longdouble))
    threshold = target - 64 * np.finfo(float).eps * total[-1]
    return float(z[order[np.searchsorted(total, threshold)]])


def revision_slope(past, q, d, K, P):
    events = []
    residual = []
    for j, k in enumerate(K):
        n = len(past) - k + 1
        events.append(d[:n, j])
        y = np.lib.stride_tricks.sliding_window_view(past, k, axis=0).sum(-1)
        residual.append(y[..., None] - q[:n, j])
    active = np.flatnonzero(np.any(events[-1] != 0, axis=1))
    if len(active) < 2 or np.ptp(active) < max(K):
        return 0.0
    return slope(np.concatenate(residual), np.concatenate(events), P)


def scale(q):
    m = q.mean(-1)
    return np.sqrt(m) * np.sqrt(m.mean(-1, keepdims=True))


def recent(y, z, K, P):
    """Measure local coverage among a square-root number of completed blocks."""
    d = np.zeros_like(z)
    for j, k in enumerate(K):
        n = len(y) // k
        if n < 3:
            continue
        h = y[len(y) - n * k :].reshape(n, k, -1).sum(1)[::-1][:-1]
        start = len(y) - (np.arange(n - 1) + 2) * k
        first = np.where((y > 0).any(0), np.argmax(y > 0, axis=0), len(y))
        count = (start[:, None] >= first).sum(0)
        take = np.ceil(np.sqrt(count)).astype(int) * (count >= 2)
        use = np.arange(n - 1)[:, None] < take
        a = scale(z)[j] * (take > 0)
        if not a.any():
            continue
        lower = ((h[..., None] < z[j]) & use[..., None]).sum(0) / take[:, None].clip(1)
        upper = ((h[..., None] <= z[j]) & use[..., None]).sum(0) / take[:, None].clip(1)
        gap = P - np.clip(P, lower, upper)
        gap -= np.average(gap, weights=a, axis=0)
        d[j] = a[:, None] * np.where(abs(gap) > 64 * np.finfo(float).eps, gap, 0.0)
    return d


def retrieval_slope(past, q, d, K, P):
    x = []
    y = []
    for j, k in enumerate(K):
        s = np.lib.stride_tricks.sliding_window_view(past, k, axis=0).sum(-1)
        x.append(d[: len(s), j])
        y.append(s[..., None] - q[: len(s), j])
    dates = np.flatnonzero(np.any(x[-1] != 0, axis=(1, 2)))
    if len(dates) < 2 or np.ptp(dates) < max(K):
        return 0.0
    r = np.concatenate(x)
    use = r != 0
    knots = np.concatenate(y)[use] / r[use]
    w = np.abs(r[use])
    mass = (np.where(r > 0, P, 1 - P) * abs(r)).sum()
    order = np.argsort(knots, kind="stable")
    cum = np.cumsum(w[order], dtype=np.longdouble)
    i = np.searchsorted(cum, mass - 64 * np.finfo(float).eps * cum[-1])
    return float(knots[order[i]])


def fast(past):
    duration = len(past) - np.argmax(past > 0, axis=0)
    rate = np.sum(past, axis=0, dtype=np.longdouble) / duration
    mid = np.median(rate)
    return (rate > mid + 8 * np.spacing(float(mid))).astype(int)


def decide(past, bands, base, proposal, K, P):
    gain = np.zeros((2, len(P)))
    ok = np.zeros((2, len(P)), bool)
    for u, k in enumerate(K):
        y = np.lib.stride_tricks.sliding_window_view(past, k, axis=0).sum(-1)[..., None]
        n = len(y)

        def score(z, y=y, n=n, u=u):
            e = y - z[:n, u]
            return np.maximum(P * e, (P - 1) * e)

        delta = score(base) - score(proposal)
        active = np.abs(base[:n, u] - proposal[:n, u]) > 0.0
        for c in (0, 1):
            use = bands[:n] == c
            gain[c] += delta[use].sum(0)
            if k == max(K):
                for j in range(len(P)):
                    dates = np.flatnonzero(np.any(use & active[..., j], axis=1))
                    ok[c, j] = len(dates) >= 2 and np.ptp(dates) >= k
    full = (gain.sum(1) > 0)[:, None]
    return ok & full & (gain > 0)


def offset(y, q, a, j, h, tail_ok, P):
    use = (y <= q[:, h]) if j < h else (y > q[:, h])
    take = use & (a > 0)
    if not tail_ok or not take.any():
        return 0.0
    prob = P[j] / P[h] if j < h else (P[j] - P[h]) / (1.0 - P[h])
    w = a[take]
    r = (y[take] - q[take, j]) / w
    ix = np.argsort(r, kind="stable")
    mass = np.cumsum(w[ix], dtype=np.longdouble)
    return float(
        r[ix[np.searchsorted(mass, (prob - 64 * np.finfo(float).eps) * mass[-1])]]
    )


def conditional(past, base, K, P, pairs):
    labels = []
    issued = []
    for j, k in enumerate(K):
        r = np.lib.stride_tricks.sliding_window_view(past, k, axis=0).sum(-1)
        labels.append(r)
        issued.append(base[: len(r), j])
    y = np.concatenate(labels).ravel()
    q = np.concatenate(issued)
    a = scale(q).ravel()
    q = q.reshape(-1, len(P))
    ok = scale(issued[-1]) > 0
    b = [0.0] * len(P)
    for j, h in pairs:
        side = (
            labels[-1] <= issued[-1][..., h]
            if j < h
            else labels[-1] > issued[-1][..., h]
        )
        dates = np.flatnonzero(np.any(side & ok, axis=1))
        b[j] = offset(y, q, a, j, h, len(dates) >= 2 and np.ptp(dates) >= max(K), P)
    return b


def adjust(z, b, pairs):
    if not any(b):
        return z.copy()
    raw = z + scale(z)[..., None] * np.array(b)
    for j, h in pairs:
        raw[..., j] = (np.minimum if j < h else np.maximum)(raw[..., j], z[..., h])
    corrected = ordered(raw)
    return corrected


def assign(z, key):
    m = z.mean(-1)
    if key == "shared":
        return np.zeros_like(m, int)
    if key == "volume":
        x = m
    elif key == "uncertainty":
        x = np.divide(z[..., -1] - z[..., 0], m, out=np.zeros_like(m), where=m > 0)
    else:
        raise KeyError(key)
    middle = np.median(x, axis=-1, keepdims=True)
    return (x > middle + 32 * np.spacing(middle)).astype(int)


def quantile(r, w, p):
    ix = np.argsort(r, kind="stable")
    mass = np.cumsum(w[ix], dtype=np.longdouble)
    return float(
        r[ix[np.searchsorted(mass, (p - 64 * np.finfo(float).eps) * mass[-1])]]
    )


def estimate(past, base, keys, K, P, pairs):
    b = {key: np.zeros((len(P), 2)) for key in keys}
    for j, h in pairs:
        width = max(K) * max(2, int(np.ceil(round(P[j] / (1 - P[j]), 12))))
        direct = len(past) >= width
        offset = len(past) - width if direct else 0
        labels = []
        issued = []
        for u, k in enumerate(K):
            y = np.lib.stride_tricks.sliding_window_view(past[offset:], k, axis=0).sum(
                -1
            )
            labels.append(y)
            issued.append(base[offset : offset + len(y), u])
        z = np.concatenate(issued)
        y = np.concatenate(labels)
        w = scale(z)
        ok = w > 0.0
        p = P[j]
        if not direct:
            ok &= (y <= z[..., h]) if j < h else (y > z[..., h])
            p = P[j] / P[h] if j < h else (P[j] - P[h]) / (1 - P[h])

        longest_count = len(labels[-1])

        def support(use, span=longest_count):
            rows = np.flatnonzero(use[-span:].any(1))
            return len(rows) > 1 and np.ptp(rows) >= max(K)

        if not support(ok):
            continue
        d = y - z[..., j]
        pooled = quantile(d[ok] / w[ok], w[ok], p)
        for key in keys:
            b[key][j] = pooled
            if key == "shared" or not direct:
                continue
            groups = assign(z, key)
            for c in range(2):
                use = ok & (groups == c)
                if support(use):
                    b[key][j, c] = quantile(d[use] / w[use], w[use], p)
    return {key: v.tolist() for key, v in b.items()}


def adapt(z, b, key, pairs):
    groups = assign(z, key)
    raw = z.copy()
    w = scale(z)
    for j, h in pairs:
        raw[..., j] += w * np.asarray(b[j])[groups]
        raw[..., j] = (np.minimum if j < h else np.maximum)(raw[..., j], z[..., h])
    return ordered(raw)


def choose(past, banks, j, K, P):
    H = max(K)
    n = max(2, int(np.ceil(round(P[j] / (1 - P[j]), 12))))
    span = n * H
    stop = len(past)
    start = max(span, stop - span)
    if stop - start < 2 * H:
        return "outside", {}
    losses = {m: 0.0 for m in banks}
    for u, k in enumerate(K):
        y = np.lib.stride_tricks.sliding_window_view(past[start:], k, axis=0).sum(-1)
        for m, q in banks.items():
            r = y - q[start : start + len(y), u, :, j]
            losses[m] += float(np.maximum(P[j] * r, (P[j] - 1.0) * r).sum())
    return min(losses, key=losses.get), losses


def anchors(y, q, first, freeze, K, P):
    direction = directions(q, K)
    base = np.empty_like(q)
    proposal = np.empty_like(q)
    moves = np.empty_like(q)
    band = np.empty((len(q), q.shape[2]), int)
    for i, z in enumerate(q):
        t = first + i
        if t <= freeze:
            coef = (
                revision_slope(y[first:t], q[:i], direction[:i], K, P)
                if i >= 2 * max(K)
                else 0.0
            )
        base[i] = ordered(z + coef * direction[i, ..., None]) if coef else z
        moves[i] = recent(y[:t], base[i], K, P)
        band[i] = fast(y[:t])
        if t <= freeze:
            beta = (
                retrieval_slope(y[first:t], base[:i], moves[:i], K, P)
                if i >= 2 * max(K)
                else 0.0
            )
        proposal[i] = ordered(base[i] + beta * moves[i]) if beta else base[i]
    out = base.copy()
    pos = len(P) - 2
    for i, z in enumerate(base):
        t = first + i
        if t <= freeze:
            use = (
                decide(y[first:t], band[:i], base[:i], proposal[:i], K, P)
                if i >= 2 * max(K)
                else np.zeros((2, len(P)), bool)
            )
        active = use[band[i], pos]
        out[i, ..., pos] = np.where(
            active,
            np.clip(proposal[i, ..., pos], z[..., pos - 1], z[..., pos + 1]),
            z[..., pos],
        )
    return out


def calibrate(y, q, first, freeze, policy):
    """Freeze response coefficients before scoring. Update the input history at each issue."""
    if policy.costs is not None or len(policy.levels) < 4:
        return q.copy()
    if not first <= freeze <= first + len(q) or len(y) < first + len(q) - 1:
        raise ValueError("Invalid forecast calendar")
    K = policy.lengths
    P = np.asarray(policy.levels)
    pairs = ((0, 1), (len(P) - 1, len(P) - 2))
    keys = ("shared", "volume", "uncertainty")
    base = anchors(y, q, first, freeze, K, P)
    banks = {key: np.empty_like(base) for key in ("outside", *keys)}
    result = np.empty_like(base)
    for i, z in enumerate(base):
        t = first + i
        if t <= freeze:
            b = (
                estimate(y[first:t], base[:i], keys, K, P, pairs)
                if i >= 2 * max(K)
                else {m: np.zeros((len(P), 2)) for m in keys}
            )
            c = (
                conditional(y[first:t], base[:i], K, P, pairs)
                if i >= 2 * max(K)
                else [0.0] * len(P)
            )
            selected = [choose(y[first:t], banks, j, K, P)[0] for j, _ in pairs]
        banks["outside"][i] = adjust(z, c, pairs)
        for key in keys:
            banks[key][i] = adapt(z, b[key], key, pairs)
        result[i] = banks["outside"][i]
        for (j, _), key in zip(pairs, selected):
            result[i, ..., j] = banks[key][i, ..., j]
    return result
