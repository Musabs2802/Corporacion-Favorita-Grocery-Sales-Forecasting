"""Step 8: train the final model on all data and write the Kaggle submission file.

Run once from the project folder (about 30 minutes):
    .venv\\Scripts\\python.exe -m src.final

Three stages:
  1. Practice run  - the final setup on the practice exam (cut-offs up to 05/07/2017).
                     Gives the practice score AND how many trees each of the 16 models needs.
  2. Final run     - the same setup, every cut-off moved 3 weeks later (up to 26/07/2017),
                     so the model also learns from the practice-exam days. No exam here,
                     so each model gets the tree count found in stage 1.
  3. Submission    - guess the 16 test days (16/08-31/08/2017) and save the file for Kaggle.
"""
import json
import time

import numpy as np
import pandas as pd

from src.config import SUBMISSIONS_DIR, PROCESSED_DIR
from src.experiments import load_data, run_experiment
from src.features import make_dataset, make_features
from src.model import PARAMS, predict, train_models
from src.validation import HORIZON, TEST_START

FINAL_EXTRA = ("shop_family", "item_weekday")   # the winners of Step 7
N_CUTOFFS = 16
LAST_FINAL_CUTOFF = pd.Timestamp("2017-07-26")    # latest Wednesday whose 16 answer days end by 15/08/2017
SUBMISSION_FILE = SUBMISSIONS_DIR / "submission_lgbm_v1.csv.gz"


def main():
    start = time.time()
    data = load_data()

    # ---- 1. Practice run: score + number of trees per model -----------------------------
    practice = run_experiment(data, name="Final setup (practice run)", extra=FINAL_EXTRA,
                              n_cutoffs=N_CUTOFFS, note="Step 8: gives the tree counts")
    trees = [m.best_iteration for m in practice["models"]]
    print("Trees per model:", trees)

    # ---- 2. Final run: same setup, cut-offs 3 weeks later, fixed tree counts -------------
    print("\n=== Final training (all data up to 15/08/2017) ===", flush=True)
    cutoffs = [LAST_FINAL_CUTOFF - pd.Timedelta(weeks=k) for k in range(N_CUTOFFS)]
    print(f"Cut-offs: {min(cutoffs).date()} ... {max(cutoffs).date()}")
    X_train, Y_train, w_train = make_dataset(data["sales"], data["promo"], data["info"],
                                             cutoffs, FINAL_EXTRA)
    models = train_models(X_train, Y_train, w_train, params=PARAMS, rounds=trees)

    # ---- 3. Guess the test days and write the submission ---------------------------------
    # Clues at cut-off 16/08/2017 only use sales up to 15/08 (the table ends there) + test promotions
    X_test = make_features(data["sales"], data["promo"], TEST_START, data["info"], FINAL_EXTRA)
    guess_log = np.clip(predict(models, X_test), 0, None)          # (shop-products x 16 days)

    pairs = X_test.index.to_frame(index=False)                        # store_nbr, item_nbr
    test_days = pd.date_range(TEST_START, periods=HORIZON)
    long = pd.DataFrame({
        "store_nbr": np.repeat(pairs["store_nbr"].values, HORIZON),
        "item_nbr": np.repeat(pairs["item_nbr"].values, HORIZON),
        "date": np.tile(test_days, len(pairs)),
        "unit_sales": np.expm1(guess_log).ravel(),
    })

    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    submission = test[["id", "date", "store_nbr", "item_nbr"]].merge(
        long, on=["date", "store_nbr", "item_nbr"], how="left")[["id", "unit_sales"]]

    # Safety checks before saving: Kaggle rejects missing or negative values
    assert len(submission) == len(test), "row count differs from test.csv"
    assert submission["unit_sales"].notna().all(), "some test rows have no prediction"
    assert (submission["unit_sales"] >= 0).all(), "negative predictions"

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    submission.to_csv(SUBMISSION_FILE, index=False, float_format="%.4f", compression="gzip")
    np.save(PROCESSED_DIR / "test_guess_final.npy", guess_log)
    with open(SUBMISSIONS_DIR / "submission_lgbm_v1_info.json", "w") as f:
        json.dump({"practice_score": round(practice["score"], 4), "trees_per_model": trees,
                   "cutoffs": [str(c.date()) for c in sorted(cutoffs)], "extra_clues": FINAL_EXTRA}, f, indent=1)

    print(f"\nSaved {SUBMISSION_FILE.name}: {len(submission):,} rows, "
          f"{SUBMISSION_FILE.stat().st_size / 1e6:.1f} MB")
    print(submission["unit_sales"].describe().round(3))
    print(f"Total time: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
