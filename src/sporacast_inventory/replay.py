"""Optional Stockcast replay of as-issued order-up-to quantities."""

from operator import index

import numpy as np
import pandas as pd


def events(result, observations, *, case, level, warmup):
    """Replay one case from empty stock and an empty pipeline with lost sales."""
    from stockcast import InventoryStateDataFrame, OrderUpToPolicy, SimulationEngine
    from stockcast.core.shelf_life import ShelfLife

    if case not in result.policy.cases:
        raise ValueError("Unknown operating case")
    r, l, life = case
    dates = result.dates
    ids = list(result.ids)
    if not 0 <= index(warmup) < len(dates):
        raise ValueError("Need at least one scored order period")
    demand = observations.loc[:, ["unique_id", "ds", "y"]].copy()
    demand["unique_id"] = demand["unique_id"].astype(str)
    demand["ds"] = pd.to_datetime(demand.ds)
    frame = demand.pivot(index="ds", columns="unique_id", values="y").reindex(
        index=dates, columns=ids
    )
    y = frame.to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Missing or invalid demand on an issued date")
    freq = dates.freqstr
    offset = pd.tseries.frequencies.to_offset(freq)
    if life is not None and offset != pd.offsets.Day():
        raise ValueError(
            "The Stockcast shelf-life adapter requires daily period labels"
        )
    target = result.targets(r, l, level).to_numpy()
    demand = pd.DataFrame(
        {
            "ds": dates.repeat(len(ids)),
            "unique_id": np.tile(ids, len(dates)),
            "y": y.ravel(),
        }
    )
    initial = pd.DataFrame({"unique_id": ids, "on_hand": np.zeros(len(ids))})
    state = InventoryStateDataFrame(ids, max_lead_time=l, allow_backorders=False)
    state.initialize_from_observed(initial, opening_date=dates[0] - offset)
    shelf = (
        None
        if life is None
        else [
            ShelfLife(
                shelf_life_days=life,
                opening_lots=pd.DataFrame(
                    columns=["unique_id", "received_date", "quantity"]
                ),
            )
        ]
    )
    policies = {}
    for i in range(0, len(dates), r):
        table = pd.DataFrame(
            {
                "unique_id": ids,
                "target": target[i],
                "covered_until": dates[i] + (r + l - 1) * offset,
            }
        )
        policy = OrderUpToPolicy(
            lead_time=l,
            review_period=r,
            freq=freq,
            service_level=level,
            allow_backorders=False,
            date_column="covered_until",
        )
        policies[i] = policy.fit(
            table, target_column="target", forecast_origin=dates[i] - offset
        )
    return (
        SimulationEngine(date_column="ds")
        .run(
            policies.pop(0),
            demand,
            state,
            freq=freq,
            warmup_periods=warmup,
            policy_schedule=policies,
            processes=shelf,
            allow_target_reuse=False,
        )
        .to_event_frame()
    )


def evaluate(result, observations, *, warmup, losses=()):
    """Return equal-case averages by service level, and supported lost-sales interpolations.

    Include pre-opening sales in observations for the product-rate denominator.
    """
    if not 0 <= index(warmup) < len(result.dates):
        raise ValueError("Invalid warm-up")
    policy = result.policy
    rate = None
    if policy.costs is None:
        df = observations.loc[:, ["unique_id", "ds", "y"]].copy()
        df["unique_id"] = df["unique_id"].astype(str)
        df["ds"] = pd.to_datetime(df.ds)
        prior = pd.date_range(
            end=result.dates[warmup],
            freq=result.dates.freq,
            periods=result.opening + warmup + 1,
        )[:-1]
        hist = df.pivot(index="ds", columns="unique_id", values="y").reindex(
            index=prior, columns=result.ids
        )
        y = hist.to_numpy(dtype=float)
        if not np.isfinite(y).all() or (y < 0).any() or not y.any():
            raise ValueError(
                "Include positive sales and the full history before scoring"
            )
        rate = hist.sum(0) / (len(y) - np.argmax(y > 0, axis=0))
        rate = rate.where(rate > 0)
    totals = []
    for p in policy.levels:
        rows = []
        for case in policy.cases:
            frame = events(result, observations, case=case, level=p, warmup=warmup)
            active = frame[frame.run_window == "scoring"]
            total = active.demand.sum()
            if total <= 0:
                raise ValueError("Lost-sales percentages require positive demand")
            missed = active.lost_sales_units.sum()
            expired = active.expired_units.sum()
            held = active.ending_on_hand.sum()
            row = {
                "lost_pct": 100 * missed / total,
                "held_unit_periods": held,
                "missed_units": missed,
                "expired_units": expired,
            }
            if policy.costs is not None:
                row["cost"] = np.dot(policy.costs, [held, missed, expired])
            else:
                row["stock_periods"] = (
                    active.groupby("unique_id").ending_on_hand.mean() / rate
                ).mean()
            rows.append(row)
        totals.append(pd.DataFrame(rows).mean(0))
    curve = pd.DataFrame(totals, index=pd.Index(policy.levels, name="service"))
    points = []
    x = curve.lost_pct.to_numpy()[::-1]
    for loss in losses:
        if policy.costs is not None or not 0 <= loss <= 100:
            raise ValueError("Supply valid percentages for an unpriced contract")
        ok = bool((np.diff(x) > 0).all() and x[0] <= loss <= x[-1])
        row = {"lost_pct": loss, "supported": ok}
        for key in ("stock_periods", "expired_units"):
            row[key] = np.interp(loss, x, curve[key].to_numpy()[::-1]) if ok else np.nan
        points.append(row)
    return curve, pd.DataFrame(points)
