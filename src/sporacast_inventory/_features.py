"""Prefix-only, per-issue designs in normalized and physical coordinates."""

from dataclasses import dataclass
from operator import index

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sporacast import Covariates, Sporacast, _direct

from ._statistics import estimate, profiles, seasonal
from .providers import Issued


@dataclass(frozen=True)
class Panel:
    sales: np.ndarray
    ids: tuple
    dates: pd.DatetimeIndex
    horizon: int
    start: int
    profile: dict
    dated: dict
    normalized: dict
    ranks: dict
    valid: dict
    locations: dict
    scales: dict
    relative: dict
    rms: np.ndarray


def rank_columns(x, lead):
    finite = np.isfinite(x)
    count = finite.sum(0)
    use = finite & (count >= 3)
    use[:, lead] = False
    z = np.where(finite, x, np.inf)
    return np.where(
        use, (rankdata(z, axis=0, method="average") - 0.5) / count.clip(min=1), x
    )


def issue_scales(history, horizon):
    """The current and all earlier normalizers use only closed sales."""
    rms = []
    for t in range(1, len(history) + 1):
        recent = (history[max(0, t - horizon) : t] ** 2).mean(axis=0)
        full = (history[:t] ** 2).mean(axis=0)
        rms.append(np.sqrt(np.where(recent > 0, recent, np.where(full > 0, full, 1.0))))
    return np.asarray(rms)


def normalize(matrix, columns, scales):
    x = matrix.copy()
    for j, key in enumerate(columns):
        if key.startswith(("lag:", "mean:", "spread:", "zero_shot:")) or key.endswith(
            ":mean"
        ):
            x[:, j] /= scales
    return np.column_stack([x, scales])


def prepare(data, policy, freq, horizon, static, providers):
    """Read closed sales only. The last generated issue is one period beyond the panel."""
    horizon = index(horizon)
    if horizon < max(policy.lengths):
        raise ValueError(
            "The provider horizon must cover the longest protection period"
        )
    static = tuple(static)
    if any(
        not isinstance(key, str) or ":" in key or key in ("unique_id", "ds", "y")
        for key in static
    ) or len(set(static)) != len(static):
        raise ValueError("Use distinct, simple static column names")
    df = data.loc[:, ["unique_id", "ds", "y", *static]].copy()
    if df.empty or df.isna().any().any():
        raise ValueError("Supply complete sales and static columns")
    df["ds"] = pd.to_datetime(df["ds"])
    if df.ds.dt.tz is not None:
        raise ValueError("Use naive period labels")
    if df.unique_id.nunique() != df.unique_id.astype(str).nunique():
        raise ValueError("Ambiguous product IDs")
    df["unique_id"] = df.unique_id.astype(str)
    for key in static:
        df[key] = df[key].astype(str)
        if (df.groupby("unique_id")[key].nunique() > 1).any():
            raise ValueError("Static fields must be constant within each series")
    frame = (
        df.pivot(index="ds", columns="unique_id", values="y")
        .sort_index()
        .sort_index(axis=1)
    )
    y = np.ascontiguousarray(frame.to_numpy(dtype=float))
    if not np.isfinite(y).all() or y.min() < 0:
        raise ValueError("Use a complete, nonnegative time-by-product sales panel")
    dates = pd.date_range(frame.index[0], periods=len(y) + 1, freq=freq)
    if not frame.index.equals(dates[:-1]):
        raise ValueError("The input must use a regular common calendar")
    ids = tuple(frame.columns)
    initial = df[df.ds == dates[0]].set_index("unique_id").loc[list(ids)]
    groups = {k: tuple(initial[k]) for k in static}
    if set(providers) != {"chronos3", "ciproto"}:
        raise ValueError("Both Chronos-3 and CIProto inputs are required")
    anchor = 3 * horizon
    if len(y) < anchor:
        raise ValueError("Need three provider horizons of closed sales")
    model = Sporacast(
        freq=freq,
        horizon=horizon,
        metric="rmsse",
        source_timing="period_end",
        covariates=Covariates(static=static),
        seed=0,
    )
    prefix = df[df.ds < dates[anchor]]
    model.search_space(prefix)
    profile = model.profile_report()
    nominal = profile["support"]["nominal_calendar_period"] or 1
    onset = np.flatnonzero(y.sum(1) > 0)
    start = max(
        anchor,
        (int(onset[0]) + horizon) if len(onset) and onset[0] < anchor else anchor,
    )
    if start > len(y):
        raise ValueError("Need a full horizon after the first observed sale")
    lengths = policy.lengths
    scale = issue_scales(y, horizon)
    groups_index = {
        key: np.unique(v, return_inverse=True)[1] for key, v in groups.items()
    }

    def features(t):
        h = y[:t]
        static_args = {k: tuple(v) for k, v in groups.items()}
        parts = []
        for name in ("chronos3", "ciproto"):
            item = providers[name](
                frame.iloc[:t].copy(), horizon, dates[t], static_args.copy()
            )
            if not isinstance(item, Issued):
                raise TypeError("Provider must return Issued")
            parts.append(item.check(ids, horizon, dates[t], dates[t - 1]).copy())
        per_lead = np.concatenate(parts, axis=-1)
        dated[t] = np.stack(
            [np.concatenate([p[:, :k].sum(1) for p in parts], axis=-1) for k in lengths]
        )
        if t >= start:
            panel = model._panel(df[df.ds < dates[t]])
            if tuple(panel.ids) != ids:
                raise ValueError("Product order mismatch")
            raw, _, series, cols = _direct._design(
                panel,
                horizon=horizon,
                lags=model._profile.lags,
                windows=model._profile.windows,
                period=model._profile.period,
                training=False,
            )
            if not np.array_equal(series, np.repeat(np.arange(len(ids)), horizon)):
                raise ValueError("Missing issue features")
            base = raw.reshape(len(ids), horizon, -1)
        else:
            cols = ["lag:1"] + [
                f"{r}:{j}"
                for j in (1, horizon)
                for r in ("mean", "occurrence", "spread")
            ]
            cols += ["lead", "phase:sin", "phase:cos"]
            cols += [f"static:{key}:{r}" for key in groups for r in ("mean", "count")]
        names = list(cols) + [f"zero_shot:{j}" for j in range(per_lead.shape[-1])]
        rms = scale[t - 1]
        factors = seasonal(h, nominal, lengths)
        p = (
            profiles(h, nominal, 2, horizon, lengths, rms, factors)[0]
            if h.any()
            else np.zeros((len(lengths), len(ids), 14))
        )
        for j, k in enumerate(lengths):
            f = per_lead[:, :k].astype(float).sum(1)
            if t >= start:
                common = normalize(np.column_stack([base[:, k - 1], f]), names, rms)
            else:
                initial_features = [h[-1] / rms]
                for length in (1, horizon):
                    z = h[-length:]
                    initial_features.extend(
                        [z.mean(0) / rms, (z > 0).mean(0), z.std(0) / rms]
                    )
                angle = 2 * np.pi * (t - 1 + k) / nominal
                initial_features.extend(
                    np.full(len(ids), v) for v in (k, np.sin(angle), np.cos(angle))
                )
                for ix in groups_index.values():
                    count = t * np.bincount(ix)
                    total = np.bincount(ix, weights=h.sum(axis=0))
                    initial_features.extend(
                        [
                            (total[ix] + 10 * h.mean()) / ((count[ix] + 10) * rms),
                            count[ix],
                        ]
                    )
                common = np.column_stack([*initial_features, f / rms[:, None], rms])
            _, local, ok, extra = estimate(h, k, rms)
            z = np.column_stack((common, p[j], extra))
            ranked = rank_columns(z, names.index("lead"))
            if t < start:
                b = np.zeros_like(rms)
                d = rms
                rel = np.ones_like(rms)
            else:
                a = factors[j]
                mu = h[-horizon:].mean(0)
                b = np.where(ok, k * mu * a, k * mu * (a - 1))
                d = np.where(ok, local * np.sqrt(a) / k, rms * np.sqrt(a))
                rel = d / (rms * a)
            yield k, (tuple(names), common, ranked, ok, b, d, rel)

    dated = {}
    records = {k: [] for k in lengths}
    for t in range(1, len(y) + 1):
        for k, rows in features(t):
            records[k].append(rows)
    fields = [{} for _ in range(6)]
    for k, rows in records.items():
        target = rows[-1][0]
        for u, (names, *items) in enumerate(rows):
            if names != target:
                # Preserve the historical schema. Features unavailable at issue stay missing.
                lookup = {name: j for j, name in enumerate(names)}
                for pos in (0, 1):
                    x = items[pos]
                    items[pos] = np.column_stack(
                        [
                            x[:, lookup[n]]
                            if n in lookup
                            else np.full(len(ids), np.nan)
                            for n in target
                        ]
                        + [x[:, len(names) :]]
                    )
            for dest, arr in zip(fields, items):
                dest.setdefault(k, []).append(arr)
        for dest in fields:
            dest[k] = np.stack(dest[k])
    return Panel(y, ids, dates, horizon, start, profile, dated, *fields, scale)
