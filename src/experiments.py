"""Step 7: run experiments one at a time, and log every result.

One experiment = build the training table -> train 16 models -> score on the practice exam
                 -> write one line to reports/experiment_log.csv

Run the planned experiments from the project folder:
    .venv\\Scripts\\python.exe -m src.experiments
"""
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, ROOT
from src.features import make_dataset, make_info, make_promo_wide
from src.metric import nwrmsle
from src.model import PARAMS, predict, train_models
from src.validation import HORIZON, VALID_START, make_exam
from src.wide import make_wide

LOG_FILE = ROOT / "reports" / "experiment_log.csv"
TABLE_START = pd.Timestamp("2016-08-01")   # early enough for 16 cut-offs + 112-day clues
LAST_TRAIN_CUTOFF = VALID_START - pd.Timedelta(weeks=3)   # 05/07/2017: its answers end before the exam


def load_data():
    """Everything an experiment needs, built once."""
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    items = pd.read_parquet(PROCESSED_DIR / "items.parquet")
    stores = pd.read_parquet(PROCESSED_DIR / "stores.parquet")

    _, exam = make_exam(train, test, items)
    pairs = exam[["store_nbr", "item_nbr"]].drop_duplicates()
    return {
        "exam": exam,
        "sales": make_wide(train, pairs, TABLE_START, pd.Timestamp("2017-08-15")),
        "promo": make_promo_wide(train, test, pairs, TABLE_START, pd.Timestamp("2017-08-31")),
        "info": make_info(pairs, items, stores),
    }


def training_cutoffs(n_weeks):
    """n_weeks Wednesdays, going back one week at a time from 05/07/2017."""
    return [LAST_TRAIN_CUTOFF - pd.Timedelta(weeks=k) for k in range(n_weeks)]


def run_experiment(data, name, extra=(), n_cutoffs=8, params=None, note=""):
    """Train 16 models with the given settings, score them on the exam, and log the result."""
    params = {**PARAMS, **(params or {})}
    start = time.time()
    print(f"\n=== {name} ===", flush=True)

    X_train, Y_train, w_train = make_dataset(data["sales"], data["promo"], data["info"],
                                             training_cutoffs(n_cutoffs), extra)
    X_valid, Y_valid, w_valid = make_dataset(data["sales"], data["promo"], data["info"],
                                             [VALID_START], extra)
    models = train_models(X_train, Y_train, w_train, X_valid, Y_valid, w_valid, params=params)

    guess_log = np.clip(predict(models, X_valid), 0, None)
    exam = data["exam"]
    score = nwrmsle(exam["unit_sales"], np.expm1(guess_log).ravel(), exam["weight"])
    minutes = (time.time() - start) / 60
    print(f"--> {name}: score {score:.4f}  ({minutes:.1f} min)", flush=True)

    # Save the exam guesses so we can analyse them later without re-training
    slug = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
    np.save(PROCESSED_DIR / f"exam_guess_{slug}.npy", guess_log)

    row = pd.DataFrame([{
        "when": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "experiment": name,
        "extra_clues": "+".join(extra) or "-",
        "n_cutoffs": n_cutoffs,
        "learning_rate": params["learning_rate"],
        "num_leaves": params["num_leaves"],
        "seed": params.get("seed", "default"),
        "n_features": X_train.shape[1],
        "trees_per_model": round(np.mean([m.best_iteration for m in models])),
        "score": round(score, 4),
        "minutes": round(minutes, 1),
        "note": note,
    }])
    row.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    return {"score": score, "models": models, "guess_log": guess_log, "X_valid": X_valid}


# Round 1: first the reference (Step 6 settings), then each idea ALONE.
ROUND_1 = [
    dict(name="Reference (Step 6)", note="same settings as Step 6"),
    dict(name="+ day of month", extra=("day_of_month",), note="payday effect"),
    dict(name="16 cut-offs", n_cutoffs=16, note="twice as many training examples"),
    dict(name="+ shop x family", extra=("shop_family",), note="pooling by family within a shop"),
    dict(name="+ product weekday (all shops)", extra=("item_weekday",), note="pooled weekday pattern"),
]

# Round 2: measure the noise, combine the winners, re-test day of month with more cut-offs.
ROUND_2 = [
    dict(name="Reference, other seed", params={"seed": 7}, note="noise check: only the random seed changes"),
    dict(name="16 cut-offs + shop x family + product weekday", n_cutoffs=16,
         extra=("shop_family", "item_weekday"), note="combine round-1 winners"),
    dict(name="16 cut-offs + day of month", n_cutoffs=16, extra=("day_of_month",),
         note="was 8 cut-offs too few to learn paydays?"),
]
ROUNDS = {"round1": ROUND_1, "round2": ROUND_2}

if __name__ == "__main__":
    plan = ROUNDS[sys.argv[1] if len(sys.argv) > 1 else "round1"]
    data = load_data()
    for exp in plan:
        run_experiment(data, **exp)
    print("\n", pd.read_csv(LOG_FILE).to_string(index=False))
