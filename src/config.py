"""All folder paths for the project, in one place.

Every notebook and script imports paths from here, e.g.:
    from src.config import RAW_DIR
"""
from pathlib import Path

# The project root = the folder that contains this "src" folder
ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data"                    # original Kaggle CSV files (do not edit)
PROCESSED_DIR = ROOT / "data" / "processed"  # cleaned, faster files we create
FIGURES_DIR = ROOT / "reports" / "figures"   # charts for the README
SUBMISSIONS_DIR = ROOT / "submissions"       # files we upload to Kaggle
