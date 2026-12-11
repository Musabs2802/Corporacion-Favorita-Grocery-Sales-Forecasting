"""Step 6: turn the wide tables into a machine-learning table (clues X + answers Y).

The idea: stand at a "cut-off date" t.
  * Look BACKWARD (days before t)  -> clues (features), e.g. "average of the last 7 days"
  * Look FORWARD  (t ... t+15)     -> the 16 answers (targets) the model must learn to guess

            clues from the past            | answers: 16 days
   ... t-112 ...... t-28 ...... t-7 ... t-1 | t  t+1 ... t+15
                                            ^ cut-off date

Repeat for several cut-off dates -> many training examples.
"""
import numpy as np
import pandas as pd

HORIZON = 16


def window(wide, t, n_days):
    """The n_days columns just BEFORE day t (never t itself or later)."""
    start = t - pd.Timedelta(days=n_days)
    # Guard against a silent bug: if the table starts too late, the window would quietly be shorter
    if start < wide.columns[0]:
        raise ValueError(f"Need data from {start.date()}, but the table starts on {wide.columns[0].date()}")
    return wide.loc[:, start: t - pd.Timedelta(days=1)]


def make_promo_wide(train, test, pairs, start, end):
    """1 if the shop-product was on promotion that day, else 0. Includes the future test days."""
    rows = pd.concat([train[train["date"].between(start, end)], test],
                     ignore_index=True)[["date", "store_nbr", "item_nbr", "onpromotion"]]
    rows = rows[rows["date"].between(start, end)]
    promo = (
        rows["onpromotion"].astype("float32")
        .set_axis(pd.MultiIndex.from_frame(rows[["store_nbr", "item_nbr", "date"]]))
        .unstack("date")
    )
    promo = promo.reindex(index=pd.MultiIndex.from_frame(pairs[["store_nbr", "item_nbr"]]),
                          columns=pd.date_range(start, end))
    return promo.fillna(0).astype("float32")


EXTRA_CLUES = ["day_of_month", "shop_family", "item_weekday"]   # optional clue groups (Step 7)


def make_features(sales, promo, t, info, extra=()):
    """All clues for cut-off date t: one row per shop-product.

    sales : wide table of log1p(sales)    (rows = shop-product, columns = days)
    promo : wide table of promotions 0/1  (must include the 16 days from t)
    t     : cut-off date = the first day to predict
    info  : per shop-product facts that never change (family, perishable, store type...)
    extra : optional clue groups to switch on, from EXTRA_CLUES (Step 7 experiments)
    """
    X = {}

    # 1. Recent sales: averages over different windows (short = recent, long = stable)
    for n in [3, 7, 14, 28, 56, 112]:
        X[f"mean_{n}d"] = window(sales, t, n).mean(axis=1)
    for n in [7, 28, 112]:
        X[f"zero_days_{n}d"] = (window(sales, t, n) == 0).sum(axis=1)

    # 2. Days since the product last sold (112 = not in the last 112 days)
    sold = window(sales, t, 112).values > 0
    last_sale = np.where(sold.any(axis=1), np.argmax(sold[:, ::-1], axis=1), 112)
    X["days_since_last_sale"] = pd.Series(last_sale, index=sales.index)

    # 3. Weekday pattern: average on each weekday, over the last 4 and 12 weeks
    for weeks in [4, 12]:
        win = window(sales, t, 7 * weeks)
        for d in range(7):
            X[f"weekday{d}_mean_{weeks}w"] = win.loc[:, win.columns.dayofweek == d].mean(axis=1)

    # 4. Promotions: how often in the past, and on each of the 16 future days (known in advance!)
    for n in [14, 56]:
        X[f"promo_days_{n}d"] = window(promo, t, n).sum(axis=1)
    for h in range(HORIZON):
        X[f"promo_day{h + 1}"] = promo[t + pd.Timedelta(days=h)]

    # 5. The same product in ALL shops (pooling: more stable than one shop alone)
    item_sales = sales.groupby(level="item_nbr").mean()
    for n in [7, 28]:
        item_mean = window(item_sales, t, n).mean(axis=1)
        X[f"item_mean_{n}d"] = item_mean.reindex(sales.index.get_level_values("item_nbr")).set_axis(sales.index)

    # ---- Optional clue groups (Step 7 experiments) ----
    unknown = set(extra) - set(EXTRA_CLUES)
    if unknown:
        raise ValueError(f"Unknown extra clues: {unknown}")

    if "day_of_month" in extra:
        # Payday effect (Step 3, Q3): which day of the month is each of the 16 target days?
        for h in range(HORIZON):
            X[f"day_of_month_day{h + 1}"] = pd.Series((t + pd.Timedelta(days=h)).day, index=sales.index)

    if "shop_family" in extra:
        # How is this product's whole family selling in this shop? (pooling, like Step 5)
        groups = [sales.index.get_level_values("store_nbr"), info["family"].values]
        family_sales = sales.groupby(groups).mean()
        keys = pd.MultiIndex.from_arrays(groups)
        for n in [7, 28]:
            fam_mean = window(family_sales, t, n).mean(axis=1)
            X[f"shop_family_mean_{n}d"] = pd.Series(fam_mean.reindex(keys).values, index=sales.index)

    if "item_weekday" in extra:
        # Weekday pattern of this product across ALL shops (more stable than one shop)
        win = window(item_sales, t, 84)
        items_of_rows = sales.index.get_level_values("item_nbr")
        for d in range(7):
            day_mean = win.loc[:, win.columns.dayofweek == d].mean(axis=1)
            X[f"item_weekday{d}_mean_12w"] = pd.Series(day_mean.reindex(items_of_rows).values, index=sales.index)

    X = pd.DataFrame(X)
    # 6. Facts that never change
    return X.join(info).astype("float32")


def make_targets(sales, t):
    """The 16 answers: log1p(sales) on days t ... t+15."""
    return sales.loc[:, t: t + pd.Timedelta(days=HORIZON - 1)].values


def make_dataset(sales, promo, info, cutoffs, extra=()):
    """Stack clues (X) and answers (Y) for several cut-off dates into one big training table."""
    X = pd.concat([make_features(sales, promo, t, info, extra) for t in cutoffs], ignore_index=True)
    Y = np.concatenate([make_targets(sales, t) for t in cutoffs])
    weights = np.tile(1.0 + 0.25 * info["perishable"].values, len(cutoffs))   # perishable = 1.25
    return X, Y, weights


def make_info(pairs, items, stores):
    """Per shop-product facts: product family, perishable, shop type, shop cluster."""
    info = pairs[["store_nbr", "item_nbr"]].merge(items, on="item_nbr", how="left")
    info = info.merge(stores, on="store_nbr", how="left")
    out = pd.DataFrame({
        "store_nbr": info["store_nbr"],
        "family": info["family"].astype("category").cat.codes,
        "perishable": info["perishable"],
        "store_type": info["type"].astype("category").cat.codes,
        "store_cluster": info["cluster"],
    })
    return out.set_axis(pd.MultiIndex.from_frame(pairs[["store_nbr", "item_nbr"]]))
