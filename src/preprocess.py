"""Loading, cleaning and splitting the data."""
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import (DATA_RAW, DATA_PROCESSED, FEATURES, TARGET,
                        TEST_SIZE, RANDOM_STATE, POLLUTANTS)


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=[TARGET]).drop_duplicates()
    df["Month"] = df["Date"].dt.month
    for c in POLLUTANTS:
        if c not in df.columns:
            df[c] = float("nan")
        df.loc[df[c] < 0, c] = float("nan")     # negative concentrations are invalid
    return df.reset_index(drop=True)


def get_clean_data(save: bool = True) -> pd.DataFrame:
    df = clean(load_raw())
    if save:
        DATA_PROCESSED.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PROCESSED, index=False)
    return df


def split(df: pd.DataFrame):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
