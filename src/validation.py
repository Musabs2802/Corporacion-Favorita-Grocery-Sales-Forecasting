"""The practice exam (validation set).

The real Kaggle test:     16 days, starts on a Wednesday (16/08/2017),
                          every shop x every product, zero-sale days included.
Our practice exam copies that exactly, but uses 16 days we already know the answers to.
"""
import pandas as pd

HORIZON = 16                                  # we always predict 16 days ahead
VALID_START = pd.Timestamp("2017-07-26")      # a Wednesday, like the real test
TEST_START = pd.Timestamp("2017-08-16")


def make_exam(train, test, items, start=VALID_START):
    """Split the data into the past (allowed to learn from) and the exam (the answers).

    Returns:
        history : all rows BEFORE `start`  -> the only data a model may use
        exam    : one row per shop x product x day for the 16 exam days,
                  with the real unit_sales (0 where nothing was sold)
    """
    end = start + pd.Timedelta(days=HORIZON - 1)

    # 1. The past: strictly before the exam starts (no peeking!)
    history = train[train["date"] < start]

    # 2. Every shop-product pair that Kaggle asks us about, for every exam day
    pairs = test[["store_nbr", "item_nbr"]].drop_duplicates()
    days = pd.DataFrame({"date": pd.date_range(start, end)})
    exam = pairs.merge(days, how="cross")

    # 3. Attach the real sales; missing rows mean nothing was sold -> 0
    actual = train.loc[train["date"].between(start, end),
                       ["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"]]
    exam = exam.merge(actual, on=["date", "store_nbr", "item_nbr"], how="left")
    exam["unit_sales"] = exam["unit_sales"].fillna(0).clip(lower=0)
    # Note: for zero-sale rows the train file has no promotion info -> assume False
    exam["onpromotion"] = exam["onpromotion"].fillna(False).astype(bool)

    # 4. Scoring weight: perishable items count 1.25x
    perishable = exam["item_nbr"].map(items.set_index("item_nbr")["perishable"]).fillna(0)
    exam["weight"] = 1.0 + 0.25 * perishable

    exam = exam[["date", "store_nbr", "item_nbr", "onpromotion", "unit_sales", "weight"]]
    return history, exam.sort_values(["store_nbr", "item_nbr", "date"], ignore_index=True)
