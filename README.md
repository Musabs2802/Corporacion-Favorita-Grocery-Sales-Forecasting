# Grocery Sales Forecasting — Corporación Favorita (Kaggle)

Forecasting daily unit sales for ~3,900 products across 54 stores of an Ecuadorian supermarket chain, 16 days ahead.

> 🚧 Work in progress — this README grows as the project progresses.

## The problem
- **Data:** 125 million rows of daily sales from 01/01/2013 to 15/08/2017.
- **Goal:** predict unit sales for every store × product × day from 16/08/2017 to 31/08/2017 (3.37 million predictions).
- **Metric:** NWRMSLE — an error measured on a log scale (so relative mistakes matter), with perishable items weighted 1.25×.

## Project structure
```
data/               Kaggle CSV files (not in git — download from Kaggle)
data/processed/     cleaned, faster files created by the code
notebooks/          step-by-step analysis and experiments
src/                reusable Python code
reports/figures/    charts used in this README
```

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m src.check_setup        # checks packages and data files
```
Download the data from the [Kaggle competition page](https://www.kaggle.com/c/favorita-grocery-sales-forecasting/data) into `data/`.

## Validation
Practice exam = the 16 days from 26/07/2017 (a Wednesday, like the real test) to 10/08/2017, every store × product (zeros included). Models may only learn from data before 26/07/2017.

## Results
| Model | Validation score (lower is better) | Kaggle private score |
|---|---|---|
| Predict 0 everywhere | 1.3527 | |
| Predict 1 everywhere | 1.0636 | |
| Repeat last known day | 0.7585 | |
| 14-day average (plain units) | 0.6177 | |
| 14-day average (log1p) | 0.5931 | |
| 28-day average (log1p) | 0.5859 | |
| 28-day average (log1p) + shop weekday pattern | 0.5788 | |
| LightGBM, 16 models (one per day ahead), 49 features, 8 weekly cut-offs | 0.5300 | |
| + 16 weekly cut-offs + shop×family and product-weekday features (58 features) | **0.5269** | **0.51748** (public 0.52257) |

The final model is retrained with all cut-offs moved 3 weeks later (data up to 15/08/2017), using the per-day tree counts found on the validation period ([src/final.py](src/final.py)).

## Experiments
Every experiment changes one thing and is logged in [reports/experiment_log.csv](reports/experiment_log.csv).

| Idea | Change vs 0.5300 | Kept? |
|---|---|---|
| 16 weekly cut-offs instead of 8 (2× training examples) | −0.0024 | ✅ |
| Product weekday pattern across all shops | −0.0005 (borderline) | ✅ in combination |
| Shop × family recent sales | −0.0001 (same as seed noise) | ✅ in combination |
| Day-of-month (payday) feature | +0.0039 (8 cut-offs), +0.0016 (16 cut-offs) | ❌ |
| Forcing 0 for products with no history | ~0 (model already predicts ≈0) | ❌ not needed |

**What didn't work, and why:** the payday effect is real in the data, but with weekly cut-offs each per-day model sees each day of the month only once or twice, so the feature lets the model memorize single dates (overfitting) instead of learning a payday rule.
