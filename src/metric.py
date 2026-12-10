"""Kaggle's scoring formula: NWRMSLE (lower is better, 0 = perfect).

In plain words:
  1. Turn real sales and guesses into log1p "steps".
  2. Take the difference for every row (the mistake), and square it.
  3. Average the squared mistakes, giving perishable rows weight 1.25.
  4. Take the square root.
"""
import numpy as np


def nwrmsle(y_true, y_pred, weights):
    """Score guesses the same way Kaggle does.

    y_true  : real unit sales
    y_pred  : our guesses
    weights : 1.25 for perishable items, 1.0 for the rest
    """
    y_true = np.clip(np.asarray(y_true, dtype=float), 0, None)   # no negatives
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    weights = np.asarray(weights, dtype=float)

    mistakes = np.log1p(y_pred) - np.log1p(y_true)
    return float(np.sqrt(np.sum(weights * mistakes ** 2) / np.sum(weights)))
