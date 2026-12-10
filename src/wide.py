"""The "wide table": one row per shop-product, one column per day.

Long format (the original file)        Wide format (this module)
date        shop item sales            shop item | 07-24  07-25  07-26
2017-07-24  1    A    3         --->   1    A    |   3      0      5
2017-07-26  1    A    5                1    B    |   0      2      0
2017-07-25  1    B    2

Why wide?
  * Missing days become real zeros automatically (Step 3, Q4).
  * "Average of the last 14 days" = average of the last 14 columns -> fast and easy.
"""
import numpy as np
import pandas as pd


def make_wide(train, pairs, start, end):
    """Sales in log1p steps, one row per (store_nbr, item_nbr) in `pairs`, one column per day.

    pairs : DataFrame with columns store_nbr, item_nbr (defines the rows and their order)
    start, end : first and last day (columns) to include
    """
    rows = train[train["date"].between(start, end)]
    sales = np.log1p(rows["unit_sales"].clip(lower=0))
    wide = (
        sales.set_axis(pd.MultiIndex.from_frame(rows[["store_nbr", "item_nbr", "date"]]))
        .unstack("date")
    )
    wide = wide.reindex(
        index=pd.MultiIndex.from_frame(pairs[["store_nbr", "item_nbr"]]),
        columns=pd.date_range(start, end),
    )
    return wide.fillna(0).astype("float32")   # missing day = nothing sold = 0
