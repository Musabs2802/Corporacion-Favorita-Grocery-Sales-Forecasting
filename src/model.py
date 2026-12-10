"""Step 6: train 16 LightGBM models - one for each day ahead.

Model 1 learns "clues -> sales tomorrow", model 2 learns "clues -> sales in 2 days", ...
Each day ahead gets its own specialist, because guessing 1 day ahead and
16 days ahead are different problems (the further away, the less the recent days matter).
"""
import time

import lightgbm as lgb
import numpy as np

HORIZON = 16

PARAMS = {
    "objective": "regression",   # learn to minimise squared mistakes (on log1p sales = Kaggle's score)
    "learning_rate": 0.1,        # how big each correction step is
    "num_leaves": 31,            # how complex each small tree can be
    "min_data_in_leaf": 200,     # each final group must have >= 200 rows (avoids learning noise)
    "feature_fraction": 0.8,     # each tree sees a random 80% of the clues
    "bagging_fraction": 0.8,     # each tree sees a random 80% of the rows
    "bagging_freq": 1,
    "num_threads": 8,
    "verbose": -1,
}
CATEGORICAL = ["store_nbr", "family", "store_type", "store_cluster"]   # labels, not amounts


def train_models(X_train, Y_train, w_train, X_valid=None, Y_valid=None, w_valid=None,
                 max_rounds=1000, params=PARAMS, rounds=None):
    """Train one model per day ahead.

    With a validation set: stop each model when the exam score stops improving (early stopping).
    Without one (final model): use `rounds` (a list of 16 tree counts, e.g. from validation).
    """
    models = []
    start = time.time()
    for h in range(HORIZON):
        train_set = lgb.Dataset(X_train, Y_train[:, h], weight=w_train,
                                categorical_feature=CATEGORICAL)
        if X_valid is not None:
            valid_set = lgb.Dataset(X_valid, Y_valid[:, h], weight=w_valid, reference=train_set,
                                    categorical_feature=CATEGORICAL)
            model = lgb.train(params, train_set, max_rounds, valid_sets=[valid_set],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            model = lgb.train(params, train_set, rounds[h])
        models.append(model)
        print(f"   day {h + 1:2d} ahead: {model.best_iteration or model.current_iteration():4d} trees "
              f"({time.time() - start:.0f}s)", flush=True)
    return models


def predict(models, X):
    """Guesses for all 16 days (log1p steps), shape (rows, 16)."""
    return np.stack([m.predict(X, num_iteration=m.best_iteration or None) for m in models], axis=1)
