"""Step 2: convert the raw Kaggle CSV files into small, fast parquet files.

Run once from the project folder (takes a few minutes):
    .venv\\Scripts\\python.exe -m src.make_dataset

Three tricks keep memory low:
  1. Small number types  - store_nbr fits in int8 (max 127), so we don't need int64.
  2. Read in chunks      - read 10 million rows at a time instead of 125 million at once.
  3. Keep recent data    - only rows from START_DATE onward.
"""
import time

import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR

START_DATE = pd.Timestamp("2016-01-01")
CHUNK_SIZE = 10_000_000

# Smallest number type that safely fits each column
TRAIN_DTYPES = {
    "id": "int32",          # up to ~2.1 billion, we have ~128 million
    "store_nbr": "int8",    # 1..54
    "item_nbr": "int32",    # up to ~2.1 million
    "unit_sales": "float32",
    "onpromotion": "boolean",  # True / False / missing
}


def convert_train():
    """Read train.csv in chunks, keep rows from START_DATE, save as parquet."""
    kept_chunks = []
    reader = pd.read_csv(
        RAW_DIR / "train.csv",
        dtype=TRAIN_DTYPES,
        parse_dates=["date"],
        chunksize=CHUNK_SIZE,
    )
    for i, chunk in enumerate(reader, start=1):
        chunk = chunk[chunk["date"] >= START_DATE]
        kept_chunks.append(chunk)
        print(f"   chunk {i:2d}: kept {len(chunk):>11,} rows")

    train = pd.concat(kept_chunks, ignore_index=True)

    # Missing promotion info -> assume "not on promotion"
    train["onpromotion"] = train["onpromotion"].fillna(False).astype(bool)

    train.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    return train


def convert_test():
    test = pd.read_csv(
        RAW_DIR / "test.csv",
        dtype={k: v for k, v in TRAIN_DTYPES.items() if k != "unit_sales"},
        parse_dates=["date"],
    )
    test["onpromotion"] = test["onpromotion"].fillna(False).astype(bool)
    test.to_parquet(PROCESSED_DIR / "test.parquet", index=False)
    return test


def convert_small_files():
    """The small helper tables: just fix the date columns and save."""
    files = {
        "items": [],
        "stores": [],
        "oil": ["date"],
        "holidays_events": ["date"],
        "transactions": ["date"],
    }
    for name, date_cols in files.items():
        df = pd.read_csv(RAW_DIR / f"{name}.csv", parse_dates=date_cols)
        df.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
        print(f"   {name:16s} {len(df):>7,} rows")


def mb(df):
    return df.memory_usage(deep=True).sum() / 1e6


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()

    print("1) train.csv")
    train = convert_train()
    print(f"   -> {len(train):,} rows, {mb(train):,.0f} MB in memory, "
          f"{train['date'].min().date()} to {train['date'].max().date()}")

    print("2) test.csv")
    test = convert_test()
    print(f"   -> {len(test):,} rows, {mb(test):,.0f} MB in memory")

    print("3) small files")
    convert_small_files()

    print("\nFiles on disk:")
    for f in sorted(PROCESSED_DIR.glob("*.parquet")):
        print(f"   {f.name:26s} {f.stat().st_size / 1e6:>8,.1f} MB")
    print(f"\nDone in {(time.time() - start) / 60:.1f} minutes.")
