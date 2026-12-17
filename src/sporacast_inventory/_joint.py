"""As-issued joint estimates and predictors for the residual model."""

import numpy as np


def _ordered(z):
    values = np.sort(np.maximum(z, 0.0), axis=-1)
    # Equal-weight isotonic projection for nested durations.
    return np.stack(
        [
            np.maximum.reduce(
                [
                    np.minimum.reduce(
                        [values[i : h + 1].mean(0) for h in range(j, len(values))]
                    )
                    for i in range(j + 1)
                ]
            )
            for j in range(len(values))
        ]
    )


def _prefix(past, spans, levels, dated):
    """One cold-start forecast. Train on each complete window from period zero."""
    end, n = past.shape
    width = max((np.shape(x)[-1] for u, x in dated.items() if 0 <= u <= end), default=0)
    if end < max(spans):
        raise ValueError("Need a closed window of each requested length")
    if not np.isfinite(past).all() or np.min(past) < 0:
        raise ValueError("Invalid observed sales")
    total = np.vstack([np.zeros(n), past.cumsum(0)])
    nonzero = np.vstack([np.zeros(n), (past > 0).cumsum(0)])

    def row(t, j, k):
        count = max(t, 1)
        features = np.column_stack(
            (
                np.full(n, k),
                np.full(n, t),
                past[t - 1] if t else np.zeros(n),
                total[t] / count,
                nonzero[t] / count,
                total[t] / np.maximum(nonzero[t], 1),
                total[t] - total[max(t - k, 0)],
            )
        )
        if width == 0:
            return features
        inputs = np.zeros((n, width))
        if t in dated:
            z = np.asarray(dated[t], dtype=float)
            if z.shape != (len(spans), n, width) or not np.isfinite(z).all():
                raise ValueError("Dated features must match lengths and items")
            inputs = z[j]
        return np.column_stack((features, np.full(n, int(t in dated)), inputs))

    x = []
    targets = []
    test = []
    for close in range(1, end + 1):
        for j, k in enumerate(spans):
            if close >= k:
                x.append(row(close - k, j, k))
                targets.append(total[close] - total[close - k])
    for j, k in enumerate(spans):
        test.append(row(end, j, k))
    y = np.concatenate(targets)
    a = np.vstack(x)
    shape = (len(spans), n, len(levels))
    if np.ptp(y) == 0:
        return np.full(shape, y[0]), "constant", len(y)
    if not np.any(np.ptp(a, axis=0)):
        return (
            np.broadcast_to(np.quantile(y, levels), shape).copy(),
            "empirical",
            len(y),
        )
    from catboost import CatBoostRegressor

    objective = "MultiQuantile:alpha=" + ",".join(f"{p:g}" for p in levels)
    model = CatBoostRegressor(
        loss_function=objective,
        iterations=160,
        depth=6,
        learning_rate=0.05,
        border_count=64,
        l2_leaf_reg=3.0,
        random_seed=0,
        has_time=True,
        allow_writing_files=False,
        verbose=False,
        thread_count=1,
    )
    model.fit(a, y)
    q = model.predict(np.vstack(test), thread_count=1).reshape(shape)
    return _ordered(q), "prefix", len(y)


def joint_features(grid, location, scale):
    """Form model inputs in the original learner's own target coordinates.

    Grid axes are origin, item and probability for one protection length.
    The last columns are also the offsets for residual fitting.
    """
    g = np.asarray(grid, dtype=float)
    b = np.asarray(location, dtype=float)
    s = np.asarray(scale, dtype=float)
    if (
        g.ndim != 3
        or g.shape[-1] < 2
        or len(g) == 0
        or g.shape[:2] != s.shape
        or s.shape != b.shape
    ):
        raise ValueError("Origin and item axes must agree")
    if any(not np.isfinite(x).all() for x in (g, b, s)) or np.any(s <= 0):
        raise ValueError("Need finite quantities and positive scales")
    if g.min(initial=0) < 0 or np.diff(g, axis=-1).min(initial=0) < -1e-8:
        raise ValueError("Expected ordered nonnegative quantities")
    z = (g - b[..., None]) / s[..., None]
    delta = np.diff(g, axis=0, prepend=g[:1]) / s[..., None]
    spacing = np.diff(z, axis=-1)
    return np.concatenate(
        (z[..., -1:] - z[..., :1], spacing[..., -1:] - spacing[..., :1], delta, z),
        axis=-1,
    )


def starter_joint(history, lengths, levels, dated):
    t = len(history)
    eligible = [j for j, k in enumerate(lengths) if k <= t]
    if not eligible:
        # No completed protection total. The empirical daily distribution is
        # conditional on the item's own observations.
        q = np.quantile(history, levels, axis=0).T
        return _ordered(np.stack([k * q for k in lengths]))
    use = tuple(lengths[j] for j in eligible)
    ex = {u: z[eligible] for u, z in dated.items() if u <= t}
    a, _, _ = _prefix(history, use, levels, ex)
    return _ordered(
        np.stack(
            [
                a[j] if j < len(use) else a[-1] * (k / use[-1])
                for j, k in enumerate(lengths)
            ]
        )
    )
