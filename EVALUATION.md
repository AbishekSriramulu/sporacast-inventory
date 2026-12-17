# Inventory evaluation · 0.1.0

These are retrospective local replays against the published figures in [Filotas Theodosiou’s study](https://medium.com/@filotastheodosiou/on-task-specific-global-models-and-foundation-models-for-time-series-forecasting-an-empirical-c6c3e95f0f39). The study’s exact scoring dates, opening ledgers, order rounding and individual comparator forecasts could not all be verified. The dates were already known during development. All placements below are provisional. This evaluation measures operating cost or stock held at matched lost sales. It does not measure net profit or establish performance on unseen data.

## VN2

The automatic selector retained **LightGBM with occurrence and positive-size features** (`size`) after 37 historical three-week comparison blocks. At the declared 80% service, the replay cost **€11,231.20**, or €803.80 (6.68%) below the lowest €12,035 shown in [Figure C1](https://filotastheodosiou.com/assets/articles/2026-12-01_fm-levers/12_figure_c1.png). This would place first at that setting if the replay conditions match.

| Service target | Lost sales | Stock in unit-weeks | Unmet units | Total cost |
| ---: | ---: | ---: | ---: | ---: |
| 80% | 7.75% | 46,681 | 1,895 | €11,231.20 |
| 85% | 5.14% | 56,923 | 1,257 | €12,641.60 |
| 90% | 2.91% | 69,166 | 711 | €14,544.20 |
| 95% | 0.99% | 94,553 | 242 | €19,152.60 |

The [VN2 competition](https://datasource.dev/en/home/data-science-competitions-for-startups/vn2-inventory-planning-challenge-b5f9bcf7-1b97-4139-a70c-ca7e89e565d7/description) panel covers 599 store-product series from 12 April 2021. Use the sales table through 29 April 2024 and the original store and product group metadata. The first review was 20 November 2023. After nine warm-up weeks, the 15 scored weeks ran from 22 January through 29 April 2024. Review weekly with two weeks of lead time and no expiry. Round targets up to whole units. Each unit held at week end costs €0.20 and each missed unit costs €1.

## FreshRetailNet-50K · store 409

The selector retained **joint multi-quantile CatBoost** (`joint`). Only its curve met the strict decreasing-loss requirement during the two earlier four-day comparison blocks. The earlier loss interval of 11.05% to 12.42% excluded the rates below. The selection therefore reflects the default rule, with no demonstrated advantage over alternatives at those rates before scoring.

All four points fell inside the scored curve, which spanned 3.46% to 8.28% lost sales. **Scaled LightGBM held less stock at every matched point** in [Figure 8](https://filotastheodosiou.com/assets/articles/2026-12-01_fm-levers/08_figure_8.png).

| Lost sales | Stock days | Scaled LightGBM days, approx. | Extra stock | Expired units | Estimated place |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 1.3809 | 1.3322 | 3.66% | 291.7 | 2 of 3 |
| 6% | 1.2073 | 1.1589 | 4.17% | 247.0 | 2–3 of 4 |
| 7% | 1.1013 | 1.0395 | 5.94% | 221.2 | 3 of 4 |
| 8% | 1.0033 | 0.9445 | 6.22% | 197.6 | 3 of 4 |

Places count this package and only the published tree curves covering each rate. Straight lines between adjacent service markers give the matched points. A two-pixel allowance on both axes leaves the order against unscaled LightGBM uncertain at 6%. That curve does not reach 5%. These are chart readings, with no extrapolation.

Use [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) recorded `sale_amount` for all 116 products in store 409, with store and first category as static fields. The daily panel starts 28 March 2024. The first review was 11 May. After 30 warm-up days, scoring covered 10–30 June 2024. The 20 equally weighted cases cross review periods of 1 and 2 days, lead times of 1 and 2 days, and shelf lives of 2, 3, 4, 5 and 10 days. Targets are fractional.

Lost sales are unmet units divided by recorded sales. For each product, divide mean ending stock by its mean daily sales from its first positive sale through the day before scoring. Average over products with positive rates. Expired units are the total over all products and scored dates, averaged across cases. Interpolate the case averages at matched loss percentages.

## Forecast inputs

Both panels use the same package and [automatic selection rules](README.md#automatic-selection). The [selected recipes](recipes.json) record the policy and zero-based schedule for each panel. Generate features from the closed history at every issue, then fit on all fully observed protection windows. The final scored date is supplied as an observation to the evaluator and excluded from model fitting for that issue. The selected model stays fixed while its trees refit on newly closed data.

- [Chronos-3 Large](https://huggingface.co/amazon/chronos-3-large/tree/7145d9f8c5e26d06b13dd03a26cb3276e22be9f6) supplied its native mean and deciles in bfloat16 inference with cross-learning off. The study author reports FreshRetailNet in Chronos-3 pretraining, which limits any claim of independent generalization.
- [CIProto](https://huggingface.co/ContinuousIntelligence/ci-proto/tree/ee3031351a151e3f6febf8c62b53e6ea1008bef6) supplied its median and deciles with the released test-time augmentation configuration and static fields.

This evaluation reused dated provider outputs. File hashes, panel order and issue dates were checked at all 159 weekly and 94 daily origins per provider. Only the tree models produce the inventory forecasts. Recorded sales can be lower than customer demand during stockouts.

## Replay checks

[Stockcast 0.2.0](https://github.com/FilTheo/stockcast/releases/tag/v0.2.0) used order-up-to replenishment, an empty opening stock and pipeline, lost sales without backorders and first-in, first-out depletion. All service levels used the same policy within each case. An independent ledger checked orders, receipts, ending stock, shortages and expiry across 57,504 weekly and 473,280 daily item events including warm-up. Maximum absolute discrepancies were zero and below 4 × 10⁻¹⁴ units respectively.
