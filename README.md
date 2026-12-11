# Grocery Sales Forecasting — Corporación Favorita (Kaggle)

Forecasting daily unit sales for **3,901 products × 54 stores**, **16 days ahead**, for an Ecuadorian supermarket chain.
Built from scratch: data pipeline, leak-free validation, baselines, feature engineering, a 16-model LightGBM forecaster and logged experiments.

| | NWRMSLE (lower is better) |
|---|---|
| Best simple baseline (28-day log average + store weekday pattern) | 0.5788 |
| **Final model — validation** | **0.5269** (9.0% better than the baseline) |
| **Final model — Kaggle private leaderboard** (late submission) | **0.51748** (public: 0.52257) |

## Highlights
- **Large data, small memory:** 125 M rows (5 GB CSV) → typed, chunked, filtered to 2016+ → 449 MB Parquet that loads in 2 seconds.
- **A validation set that mirrors the test:** 16 days, starting on the same weekday, every store × product including zero-sale days. Validation (0.5269) tracked the Kaggle private score (0.5175) closely.
- **Direct multi-horizon forecasting:** 16 LightGBM models (one per day ahead), 58 features from a store-item × date matrix, trained on 16 weekly cut-off dates (3.4 M rows).
- **Disciplined experiments:** one change at a time, a seed-noise check, every run logged — including the ideas that failed and why.

## 1. The problem
- **Data:** daily sales per store and product, 01/01/2013 – 15/08/2017, plus promotions, product, store, holiday and oil-price tables.
- **Task:** predict unit sales for every store × product × day from 16/08/2017 to 31/08/2017 — **3,370,464 predictions**.
- **Metric:** NWRMSLE — root mean squared error on `log(1 + sales)`, perishable items weighted 1.25×. Being 3× too high on a slow seller costs far more than being 10% off on a best seller.

## 2. What the data said (→ [EDA notebook](notebooks/02_eda.ipynb))
Every exploratory question had to lead to a modelling decision:

| Finding | Decision |
|---|---|
| **37%** of store-product-days are missing from the file — they are zero sales | Rebuild the full grid and fill zeros |
| Sales are very skewed (median 4 units, max 89,440) | Train on `log1p(sales)` — the metric's own scale |
| Sunday **+28%**, Thursday **−21%** vs an average day | Weekday features; validation starts on the test's weekday |
| Promotions ≈ **+71%** units, and test promotions are known in advance | Past and future promotion features |
| Earthquake (04/2016), store 52 opened 04/2017, 60 test products without history | Train on recent windows; check new-product handling |

<img src="reports/figures/02_weekday.png" width="560">

## 3. Validation (→ [notebook](notebooks/03_validation.ipynb))
A practice exam built exactly like the Kaggle test: **26/07/2017 – 10/08/2017** (16 days, starting on a Wednesday), every store × product with zeros included (3,370,464 rows — the same size as the test). Models only see data before 26/07/2017. A unit-tested metric ([src/metric.py](src/metric.py)) and an explicit **leakage test** (features are identical with and without the validation days) guard the setup.

## 4. Baselines (→ [notebook](notebooks/04_baselines.ipynb))

| Baseline | Validation |
|---|---|
| Predict 0 | 1.3527 |
| Repeat the last known day | 0.7585 |
| 14-day average of units | 0.6177 |
| 14-day average of `log1p(units)` | 0.5931 |
| 28-day average of `log1p(units)` | 0.5859 |
| + store-level weekday pattern | **0.5788** |

Two lessons: average in the metric's scale (log), and pool noisy patterns — a weekday pattern per product made things *worse*, per store made them better.

<img src="reports/figures/07_baseline_windows.png" width="560">

## 5. Model (→ [notebook](notebooks/05_lightgbm.ipynb))
At each **cut-off date** *t*, features look back, targets look forward:

```
 features: last 3…112 days, weekday means, promotions      targets: log1p(sales) on days t … t+15
 ───────────────────────────────────────────────────────── | ──────────────────────────────────────
                                                           t (always a Wednesday)
```

| Feature group | Examples |
|---|---|
| Recent sales | mean of `log1p(sales)` over 3, 7, 14, 28, 56, 112 days; zero-sale day counts; days since last sale |
| Weekday pattern | mean per weekday over the last 4 and 12 weeks (per store-product, and per product across stores) |
| Promotions | promotion days in the last 14/56 days; promotion flag on each of the 16 target days |
| Pooled signals | product's mean across all stores; product family's mean within the store |
| Static | store, store type, cluster, product family, perishable |

**16 models, one per day ahead:** predicting tomorrow and predicting 16 days out are different problems, and since every cut-off is a Wednesday, each model also has a fixed target weekday. The model beats the best baseline on every day of the horizon:

<img src="reports/figures/08_score_per_day.png" width="640">

## 6. Experiments (→ [notebook](notebooks/06_experiments.ipynb), [log](reports/experiment_log.csv))
One change at a time against a reference of 0.5300. Re-training with only a different random seed moved the score by 0.0001, so smaller changes were treated as noise.

<img src="reports/figures/10_experiments.png" width="680">

| Idea | Change | Kept? |
|---|---|---|
| 16 weekly cut-offs instead of 8 | −0.0024 | ✅ |
| Product weekday pattern across all stores | −0.0005 (borderline) | ✅ in combination |
| Store × family recent sales | −0.0001 (noise level) | ✅ in combination |
| **All three combined** | **−0.0031 → 0.5269** | ✅ final |
| Day-of-month (payday) feature | +0.0039 (8 cut-offs), +0.0016 (16 cut-offs) | ❌ |
| Forcing 0 for products with no history | ≈ 0 (the model already predicts ≈ 0) | ❌ not needed |

**What didn't work, and why:** the payday effect is real (days 1–5 of the month sell 7–20% more), but with weekly cut-offs each per-day model sees each day of the month only once or twice — so the feature let the model memorize single dates instead of learning a rule.

## 7. Final model and submission (→ [notebook](notebooks/07_final_submission.ipynb))
The final model ([src/final.py](src/final.py)) reuses the validated setup with every cut-off moved 3 weeks later (training data up to 15/08/2017) and the per-day tree counts found by early stopping on validation. The forecast keeps the weekly shape of real sales:

<img src="reports/figures/11_forecast.png" width="680">

**Worth knowing:** summed over all products, the forecast is ~24% below real totals. That is expected — a model trained on log error predicts the *typical* day, not the *mean* day. It is the right choice for this metric, but not for questions like "how many total units should we order?", which need a model trained on plain units.

## Limitations and next steps
- **Promotion data in training is incomplete:** the training file only records promotions for rows with sales, so "on promotion" partly implies "sold something" there. In the test file, promotions are given for every row.
- **Early stopping used the validation period** (slightly optimistic validation score); hyperparameters were not tuned; one seed per run.
- **Next ideas:** cut-offs spread across more months (so calendar effects like payday can be learned), seed averaging, hyperparameter tuning, a neural network to ensemble with LightGBM.

## Reproduce
Download the competition data from [Kaggle](https://www.kaggle.com/c/favorita-grocery-sales-forecasting/data) into `data/`, then:

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.check_setup               # packages and data files present?
python -m src.make_dataset              # CSV -> Parquet (~1 min)
python -m src.experiments round1        # experiments (~1 h), logged to reports/experiment_log.csv
python -m src.experiments round2        # (~30 min)
python -m src.final                     # final model + submissions/submission_lgbm_v1.csv.gz (~45 min)
python -m src.run_notebooks             # re-run all notebooks and save their outputs (~15 min)
```

Submitting needs a Kaggle API token in the environment (`KAGGLE_API_TOKEN`, e.g. from a git-ignored `.env` file):
`kaggle competitions submit favorita-grocery-sales-forecasting -f submissions/submission_lgbm_v1.csv.gz -m "..."`

## Project structure
```
notebooks/
  01_load_data.ipynb          memory-efficient loading
  02_eda.ipynb                10 questions -> modelling decisions
  03_validation.ipynb         practice exam + metric tests
  04_baselines.ipynb          simple guesses to beat
  05_lightgbm.ipynb           features, leakage test, 16-model LightGBM
  06_experiments.ipynb        experiment log analysis
  07_final_submission.ipynb   checks, forecast plot, Kaggle scores
src/
  make_dataset.py   CSV -> Parquet          wide.py         store-item x date matrix
  validation.py     practice exam           metric.py       NWRMSLE
  features.py       features and targets    model.py        16 LightGBM models
  experiments.py    logged experiments      final.py        final training + submission
  plot_style.py     chart style             run_notebooks.py, check_setup.py, config.py
reports/
  figures/          charts                  experiment_log.csv
```

Data: [Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/c/favorita-grocery-sales-forecasting) on Kaggle (not redistributed in this repository).
