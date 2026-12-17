"""All completed windows enter each fit. Replicas sum to the original row mass."""

import numpy as np
from sporacast.evaluation import Evaluation

from ._joint import joint_features, starter_joint
from ._statistics import (
    evidence,
    factors,
    increasing_horizon,
    limits,
    sample,
    shift,
    training_targets,
    weighted_quantile,
)


def importance(y):
    s = Evaluation(metric="rmsse").scale(y.T)
    ok = np.isfinite(s) & (s > 0)
    fallback = 1 / np.mean(1 / s[ok]) if ok.any() else 1.0
    w = 1 / np.where(ok, s, fallback)
    return w / w.mean()


def quantile_tree(train, target, mass, p, n, leaves, *, size=False):
    import lightgbm as lgb

    from ._statistics import min_child_rows

    minimum, divisor = factors(mass, n, p)
    params = {
        "objective": "quantile",
        "alpha": float(p),
        "learning_rate": 0.05,
        "num_leaves": int(leaves),
        "min_sum_hessian_in_leaf": minimum,
        "deterministic": True,
        "force_col_wise": True,
        "seed": 0,
        "num_threads": 1,
        "verbosity": -1,
    }
    if size:
        params.update(
            min_data_in_leaf=min_child_rows(len(target)), lambda_l2=1.0 / divisor
        )
    else:
        params.update(max_depth=6, max_bin=65, lambda_l2=3.0 / divisor)
    data = lgb.Dataset(
        train,
        label=target,
        weight=mass / divisor,
        feature_name=[f"f{i}" for i in range(train.shape[1])],
    )
    return lgb.train(params, data, num_boost_round=100 if size else 160)


def _learn(X, target, w, probe, alpha, n, role):
    if (
        len(target) < 10
        or np.ptp(target) == 0
        or not np.any(np.ptp(np.nan_to_num(X), axis=0))
    ):
        root = weighted_quantile(target, w, alpha)
        return np.broadcast_to(root, (len(probe), len(root))), np.broadcast_to(
            root, (len(X), len(root))
        )
    if role == "joint":
        from catboost import CatBoostRegressor

        loss = "MultiQuantile:alpha=" + ",".join(f"{a:g}" for a in alpha)
        model = CatBoostRegressor(
            loss_function=loss,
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
        model.fit(X, target, sample_weight=w)
        return model.predict(probe, thread_count=1), model.predict(X, thread_count=1)
    predicted = []
    fitted = []
    for j, (p, b) in enumerate(zip(alpha, limits(n, alpha))):
        if b < 2:
            val = weighted_quantile(target, w, np.array([p]))[0]
            predicted.append(np.full(len(probe), val))
            fitted.append(np.full(len(X), val))
            continue
        offset = (j - len(alpha)) if role == "residual" else None
        response = target if offset is None else target - X[:, offset]
        tree = quantile_tree(X, response, w, p, n, b)

        def predict(z, tree=tree, offset=offset):
            q = tree.predict(z, num_threads=1)
            return q if offset is None else q + z[:, offset]

        predicted.append(predict(probe))
        fitted.append(predict(X))
    return np.column_stack(predicted), np.column_stack(fitted)


def augment(data, policy, issued):
    if len(issued) > len(data.sales):
        raise ValueError("Too many historical forecasts")
    end = len(issued)
    result = {}
    for j, k in enumerate(policy.lengths):
        z = joint_features(
            issued[:, j], data.locations[k][:end], data.scales[k][:end] * k
        )
        result[k] = np.concatenate(
            (data.ranks[k][:end], np.ones_like(z[..., :1]), z), axis=-1
        )
    return result


def fit(data, policy, t, role, features=None):
    if not 1 <= t <= len(data.sales):
        raise ValueError("Issue outside observed range")
    if role not in ("joint", "direct", "residual", "separate"):
        raise ValueError("Unknown model")
    if role in ("direct", "residual") and features is None:
        raise ValueError("Missing joint features")
    y = data.sales[:t]
    lengths = policy.lengths
    levels = np.array(policy.levels)
    if t < data.start:
        if role != "joint":
            raise ValueError("Native design unavailable at issue")
        return starter_joint(y, lengths, policy.levels, data.dated)
    weight = importance(y)
    h = max(lengths)
    n, _ = evidence(weight, data.relative[h][:t], h, 1, t)
    design = data.ranks if features is None else features
    train = []
    target = []
    mass = []
    probe = []
    actual = []
    units = []
    group = []
    maturity = []
    for j, k in enumerate(lengths):
        total = training_targets(y, 1, k)
        count = t - k
        if len(total) != count or count < 1:
            raise ValueError("Incomplete window")
        b = data.locations[k][:count]
        scale = data.scales[k][:count] * k
        w = data.relative[k][:count] * weight
        a, m, _ = sample(total, b, scale, w, data.valid[k][:count])
        copies = a.shape[1]
        rows = design[k][:count].reshape(total.size, -1)
        train.append(np.repeat(rows, copies, axis=0))
        target.append(a.ravel())
        mass.append(m.ravel())
        actual.append(np.repeat(((total - b) / scale).ravel(), copies))
        units.append((m / m.sum(1, keepdims=True) * scale.reshape(-1, 1)).ravel())
        group.append(np.full(m.size, j))
        maturity.append(np.repeat(np.arange(k + 1, t + 1), len(weight) * copies))
        probe.append(design[k][t - 1])
    order = np.argsort(np.concatenate(maturity), kind="stable")
    q, fitted = _learn(
        np.concatenate(train)[order],
        np.concatenate(target)[order],
        np.concatenate(mass)[order],
        np.concatenate(probe),
        levels,
        n,
        role,
    )
    fitted = fitted[np.argsort(order)]
    unit = np.concatenate(units)
    observed = np.concatenate(actual)
    buckets = np.concatenate(group)
    raw = q.reshape(len(lengths), len(weight), len(levels))
    calibrated = []
    for j, k in enumerate(lengths):
        correction = shift(observed, fitted, unit * (buckets == j), levels)
        value = (raw[j] + correction) * (
            k * data.scales[k][t - 1, :, None]
        ) + data.locations[k][t - 1, :, None]
        calibrated.append(np.sort(np.maximum(value, 0), axis=-1))
    return increasing_horizon(np.stack(calibrated))
