# Sporacast Inventory

Forecast how much an item will sell over the **review period plus lead time**. The package fits trees on a panel of recorded sales and returns order-up-to levels at the service probabilities you request. It uses [Sporacast](https://pypi.org/project/sporacast/0.3.0/) for profiling and features, Chronos-3 and CIProto as dated predictors, and an optional [Stockcast](https://github.com/FilTheo/stockcast) replay for evaluation.

[Selected recipes](recipes.json) · [Evaluation and comparison limits](EVALUATION.md)

## Install

Use Python 3.11 or 3.12 in a fresh environment.

```sh
git clone https://github.com/AbishekSriramulu/sporacast-inventory.git
cd sporacast-inventory
python -m pip install ".[replay]"
```

For forecasting alone, use `python -m pip install .`. You supply sales and either dated forecasts from both providers or two locally loaded models. Model runtimes, weights and retail data are separate.

## Prepare your inputs

Use a pandas DataFrame with one row per product or store-product series per period. Supply a complete, regular calendar shared by all series. Use a zero for an observed period with no sales. Resolve gaps and duplicate rows before fitting.

| Field | Meaning |
| --- | --- |
| `unique_id` | Unambiguous series key. IDs are converted to strings and sorted. |
| `ds` | Timezone-free period label matching `freq`, such as `D` or `W-MON`. |
| `y` | Finite nonnegative units sold. Stockouts can censor these observations. |
| `static` columns | Optional categorical values such as store and category. Each must be constant and known from the first issue. |

Provide at least three provider horizons of closed sales. A late first sale can require more history. Use `horizon` at least as long as the largest review plus lead time. It defaults to that length.

### Use archived forecasts

The following example reads one archive per provider and first target date, such as `forecasts/chronos3/2025-03-03.npz`. Supply an archive for **every** issue, from the first date after one observation through the first date after the last observation. Generate each archive from the history available at that issue. Store IDs and ISO dates as NumPy strings.

```python
from pathlib import Path

import numpy as np
import pandas as pd
from sporacast_inventory import Issued, Policy, forecast_inventory

def archive(source):
    def issue(past, horizon, origin, static):
        path = Path("forecasts") / source / f"{origin:%Y-%m-%d}.npz"
        with np.load(path, allow_pickle=False) as data:
            return Issued(
                values=data["values"],
                ids=tuple(data["ids"].tolist()),
                last_observed=pd.Timestamp(str(data["last_observed"][()])),
                target_start=pd.Timestamp(str(data["target_start"][()])),
            )
    return issue

providers = {name: archive(name) for name in ("chronos3", "ciproto")}
```

Each callback receives a wide `past` table indexed by date, an integer horizon, the first target timestamp and a mapping of static fields to tuples in column order. The returned `values` array has shape `(series, horizon, 10)`. Its last axis contains a point estimate followed by the nine deciles from 0.1 through 0.9. Values must be finite and nonnegative, with ordered deciles. The package checks IDs, dates, shapes and values. The archive producer is responsible for the original information cutoff.

### Use local models

To generate features directly, replace `providers` with the mapping below. This example uses local snapshots, a CUDA environment with PyTorch, `chronos-forecasting==3.0.0` and `continuousintelligence==0.2.0`. See the [model revisions](EVALUATION.md#forecast-inputs). If the model runtimes need separate environments, generate archives in each environment first.

```python
from pathlib import Path
import torch
from chronos import Chronos3Pipeline
from continuousintelligence import load_model
from sporacast_inventory import local_provider

chronos = Chronos3Pipeline.from_pretrained(
    "models/chronos-3-large", device_map="cuda",
    dtype=torch.bfloat16, local_files_only=True,
)
ci = Path("models/ci-proto")
ciproto = load_model(ci / "model.ckpt", tta_config=ci / "tta.json", device="cuda")
providers = {
    "chronos3": local_provider("chronos3", chronos),
    "ciproto": local_provider("ciproto", ciproto),
}
```

## Forecast the next order

```python
import json
import pandas as pd
from sporacast_inventory import Policy, forecast_inventory

sales = pd.read_csv("sales.csv", dtype={"unique_id": str}, parse_dates=["ds"])
policy = Policy(
    cases=((1, 2, None),),
    levels=(0.80, 0.85, 0.90, 0.95),
    integer=True,
    costs=(0.20, 1.00, 0.00),
    service=0.80,
)
plan = forecast_inventory(
    sales, freq="W-MON", horizon=3, static=("store", "category"),
    policy=policy, providers=providers,
)
print(json.dumps(plan.recipe(), indent=2))
print(plan.targets(review=1, lead=2, level=0.80).iloc[-1])
```

Each case is `(review, lead, shelf_life)` in whole periods. Use `None` for unlimited life. Provide two or more increasing service probabilities. Costs are holding per unit per period, shortage per unit and expiry per unit. For a priced policy, set `service` to one of the levels. For stock comparisons at equal lost sales, omit both `costs` and `service`. Multiple cases receive equal importance. The shelf-life replay requires daily dates.

`plan.targets` returns order-up-to quantities by date and ID. With `integer=True`, it rounds these up. At each review, order the positive part of the target minus usable on-hand and outstanding orders. The raw `plan.last` array has axes `policy.lengths`, `plan.ids` and `policy.levels`. The full `plan.forecasts` array adds `plan.dates` as its leading axis.

## Automatic selection

- A profile from the first three provider horizons fixes the main lag and window definitions. Earlier issues use startup features. At issue `t`, a training example from `i` for length `k` enters the fit when `i >= 1` and `i + k <= t`. Every eligible issue is retained. Feature windows can be shorter than the expanding training history.
- The trees learn cumulative demand. Both foundation forecasts are inputs only. The joint recipe fits CatBoost across quantiles. LightGBM can fit separate quantiles, use dated joint predictions as features or estimate corrections to them. Priced whole-unit policies also support a LightGBM recipe with occurrence and partially pooled positive-size features.
- Selection uses prior inventory replays. The default is `size` for priced whole-unit orders and `joint` otherwise. For priced policies a replacement must lower total cost at the declared service and win a majority of complete blocks. For unpriced policies it must lower average stock over the common observed loss interval of strictly decreasing curves. The selector retains the default for ties or insufficient evidence. A single eligible curve provides no comparison against another model.
- With at least four unpriced levels, the package can adjust quantiles from completed forecast errors, recent sales and revisions. Return levels are ordered across probabilities and protection lengths. `plan.decision.reason` describes the selection. The selector never reads `recipes.json` or uses panel names or ID values to choose a model.

## Replay a historical period

Choose dates and the operating policy before measuring the result. The following daily example uses 95 complete dates in `observations`, with matching daily provider archives. The last date is reserved for scoring the final issue.

```python
from sporacast_inventory import check_loss_support
from sporacast_inventory.replay import evaluate

observations = pd.read_csv("daily.csv", dtype={"unique_id": str}, parse_dates=["ds"])
daily = Policy(
    cases=tuple((r, l, life) for r in (1, 2) for l in (1, 2)
                for life in (2, 3, 4, 5, 10)),
    levels=(0.80, 0.85, 0.90, 0.95),
)
history = observations[observations.ds < observations.ds.max()]
plan = forecast_inventory(
    history, freq="D", horizon=7, static=("store", "category"),
    providers=providers, policy=daily, first_issue=32, choose_at=44,
    opening=44, freeze=74, workers=1,
)
losses = (5, 6, 7, 8)
print(check_loss_support(plan.decision, losses))
curve, points = evaluate(plan, observations, warmup=30, losses=losses)
print(curve)
print(points)
```

Use zero-based positions on the common calendar. An issue at `t` sees only sales before `t`. Set `first_issue <= choose_at <= opening <= freeze <= len(history_dates)`.

| Argument | Use |
| --- | --- |
| `first_issue` | First historical replay issue. Defaults to the earliest supported date aligned with opening reviews. It does not trim training examples. |
| `choose_at` | Exclusive cutoff for recipe selection. Defaults to the number of closed dates. |
| `opening` | First returned issue and first review, by default `choose_at`. |
| `freeze` | Freeze any adaptive calibration coefficients using sales strictly before this date. Defaults to opening. For evaluation, choose a date no later than the first scored issue. |
| `workers` | Number of parallel model-fitting workers. The default is one. |

Models refit on newly closed sales. The selected recipe stays fixed for the returned period. Replay starts with empty stock and pipeline, sells oldest stock first and records unmet demand as lost sales. Warm-up orders affect stock but are excluded from scores. Include all prior observations for the stock denominator. For priced evaluation omit `losses`. For unpriced evaluation, `check_loss_support` describes the earlier selection interval, while `points.supported` describes interpolation on the scored curve. Neither extrapolates.
