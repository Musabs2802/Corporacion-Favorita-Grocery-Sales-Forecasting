"""Quick health check: are the tools installed and the data files present?

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.check_setup
"""
import importlib

from src.config import RAW_DIR

PACKAGES = ["pandas", "numpy", "pyarrow", "matplotlib", "seaborn", "sklearn", "lightgbm"]
DATA_FILES = [
    "train.csv", "test.csv", "items.csv", "stores.csv",
    "oil.csv", "holidays_events.csv", "transactions.csv", "sample_submission.csv",
]

print("1) Packages")
for name in PACKAGES:
    module = importlib.import_module(name)
    print(f"   OK  {name:12s} {module.__version__}")

print("\n2) Data files")
for name in DATA_FILES:
    path = RAW_DIR / name
    if path.exists():
        print(f"   OK  {name:22s} {path.stat().st_size / 1e6:>8,.1f} MB")
    else:
        print(f"   MISSING  {name}")

print("\nSetup check finished.")
