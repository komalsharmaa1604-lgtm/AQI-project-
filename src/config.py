"""Central configuration for the AQI project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw" / "city_day.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "clean_data.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
PREDICTIONS_PATH = ROOT / "reports" / "test_predictions.csv"
IMPORTANCE_PATH = ROOT / "reports" / "feature_importance.csv"

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
              "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
FEATURES = POLLUTANTS + ["Month"]
TARGET = "AQI"

# Indian CPCB AQI categories (upper bound inclusive)
AQI_BINS = [-1, 50, 100, 200, 300, 400, 10_000]
AQI_LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
AQI_COLORS = {"Good": "#00b050", "Satisfactory": "#92d050", "Moderate": "#ffd966",
              "Poor": "#ff9900", "Very Poor": "#ff0000", "Severe": "#7f0000"}

RANDOM_STATE = 42
TEST_SIZE = 0.2
