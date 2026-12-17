"""Build dated features using locally loaded forecasting models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

LEVELS = np.arange(1, 10) / 10


@dataclass(frozen=True)
class Issued:
    """Per-series point and nine deciles for the next horizon."""

    values: np.ndarray
    ids: tuple[str, ...]
    last_observed: pd.Timestamp
    target_start: pd.Timestamp

    def check(self, ids, horizon, origin, last):
        if (
            tuple(self.ids) != tuple(ids)
            or pd.Timestamp(self.last_observed) != last
            or pd.Timestamp(self.target_start) != origin
        ):
            raise ValueError(
                "Forecast keys do not match the issue, preceding close and product order"
            )
        z = np.asarray(self.values)
        if (
            z.shape != (len(ids), horizon, 10)
            or not np.isfinite(z).all()
            or (z < 0).any()
            or (np.diff(z[:, :, 1:], axis=-1) < 0).any()
        ):
            raise ValueError(
                "Supply one nonnegative point and nine ordered deciles per product and lead"
            )
        return z


def predict(source, model, history, h, ids, statics):
    if source not in ("chronos3", "ciproto"):
        raise ValueError("Unknown provider")
    if source == "chronos3":
        quantiles, point = model.predict_quantiles(
            history[:, None, :],
            prediction_length=h,
            quantile_levels=LEVELS.tolist(),
            batch_size=192,
            cross_learning=False,
        )
        values = np.stack([value.float().cpu().numpy()[0] for value in quantiles])
        point = np.stack([value.float().cpu().numpy()[0] for value in point])
    else:
        values = np.asarray(
            model.forecast(history, horizon=h, series_ids=ids, static_features=statics)
        ).transpose(0, 2, 1)
        if not np.allclose(model.quantiles.cpu().numpy(), LEVELS, atol=1e-6):
            raise ValueError("CIProto must return deciles")
        point = values[:, :, 4]
    if point.shape != (len(ids), h) or values.shape != (len(ids), h, 9):
        raise ValueError(f"{source} output shapes differ from the full panel")
    if not np.isfinite(point).all() or not np.isfinite(values).all():
        raise ValueError(f"{source} returned nonfinite predictions")
    # Released unconstrained heads can emit negatives and cross. Project onto
    # ordered nonnegative sales deciles at the provider boundary.
    point = np.maximum(point, 0)
    values = np.sort(np.maximum(values, 0), axis=-1)
    return np.column_stack((point.ravel(), values.reshape(-1, 9))).reshape(
        len(ids), h, 10
    )


def local_provider(source, model):
    """Wrap one local model for forecast_inventory. The caller owns its weights."""

    def issue(past, horizon, origin, static):
        import torch

        with torch.random.fork_rng(), torch.inference_mode():
            torch.manual_seed(0)
            z = predict(
                source,
                model,
                past.to_numpy(dtype=np.float32).T.copy(),
                horizon,
                list(past.columns),
                {k: list(v) for k, v in static.items()},
            )
        return Issued(z, tuple(past.columns), past.index[-1], origin)

    return issue
