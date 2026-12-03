"""Creates a realistic synthetic dataset with the same columns as the Kaggle
'Air Quality Data in India' city_day.csv. AQI is computed with a simplified
CPCB sub-index formula (max sub-index of the pollutants)."""
import numpy as np
import pandas as pd
from src.config import DATA_RAW

# concentration breakpoints -> AQI breakpoints
AQI_POINTS = [0, 50, 100, 200, 300, 400, 500]
BREAKPOINTS = {
    "PM2.5": [0, 30, 60, 90, 120, 250, 500],
    "PM10": [0, 50, 100, 250, 350, 430, 600],
    "NO2": [0, 40, 80, 180, 280, 400, 500],
    "SO2": [0, 40, 80, 380, 800, 1600, 2400],
    "CO": [0, 1, 2, 10, 17, 34, 50],
    "O3": [0, 50, 100, 168, 208, 748, 1000],
    "NH3": [0, 200, 400, 800, 1200, 1800, 2400],
}

CITY_LEVEL = {"Delhi": 1.9, "Kolkata": 1.3, "Ahmedabad": 1.25, "Hyderabad": 0.9,
              "Mumbai": 0.85, "Pune": 0.8, "Chennai": 0.7, "Bengaluru": 0.6}


def compute_aqi(df: pd.DataFrame) -> pd.Series:
    subs = [np.interp(df[p], bp, AQI_POINTS) for p, bp in BREAKPOINTS.items()]
    return pd.Series(np.max(subs, axis=0), index=df.index).round(0)


def generate(n_days: int = 1800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    frames = []
    for city, lvl in CITY_LEVEL.items():
        season = 1 + 0.55 * np.cos(2 * np.pi * (dates.dayofyear - 15) / 365)  # winter peak
        noise = lambda s: rng.lognormal(0, s, n_days)
        pm25 = 45 * lvl * season * noise(0.35)
        frames.append(pd.DataFrame({
            "City": city, "Date": dates,
            "PM2.5": pm25,
            "PM10": pm25 * rng.uniform(1.6, 2.4, n_days),
            "NO": 12 * lvl * noise(0.5),
            "NO2": 28 * lvl * season * noise(0.35),
            "NOx": 30 * lvl * noise(0.4),
            "NH3": 20 * lvl * noise(0.4),
            "CO": 0.9 * lvl * season * noise(0.45),
            "SO2": 11 * lvl * noise(0.4),
            "O3": 30 * (2 - season * 0.5) * noise(0.4),
            "Benzene": 2.5 * lvl * noise(0.5),
            "Toluene": 5 * lvl * noise(0.6),
            "Xylene": 1.5 * lvl * noise(0.6),
        }))
    df = pd.concat(frames, ignore_index=True)
    df["AQI"] = compute_aqi(df)
    for c in ["PM10", "NO", "NOx", "NH3", "Benzene", "Toluene", "Xylene", "O3"]:
        df.loc[rng.random(len(df)) < 0.06, c] = np.nan   # ~6% missing values
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(2)
    return df


if __name__ == "__main__":
    DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(DATA_RAW, index=False)
    print(f"Saved {len(data):,} rows -> {DATA_RAW}")
