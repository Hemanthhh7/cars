"""Data loading and cleaning for the Auto MPG dataset."""
from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "mpg.csv"
FEATURES = ["mpg", "displacement", "horsepower", "weight", "acceleration"]


def load_clean(path=DATA_PATH):
    """Return (clean_df, log) where log records every cleaning step."""
    df = pd.read_csv(path)
    log = {"raw_rows": len(df)}

    log["duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    log["missing_horsepower"] = int(df["horsepower"].isna().sum())
    df = df.dropna(subset=FEATURES)

    df["origin"] = df["origin"].str.title()
    df["cylinders"] = df["cylinders"].astype(int)
    df = df.reset_index(drop=True)
    log["clean_rows"] = len(df)
    return df, log
