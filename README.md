# 🌫️ Air Quality Index (AQI) Prediction using Regressors

Predicts AQI from pollutant concentrations (PM2.5, PM10, NO, NO2, NOx, NH3, CO,
SO2, O3, Benzene, Toluene, Xylene + Month) and shows results in a Streamlit dashboard.

## Metrics
| Type | Metrics |
|------|---------|
| Regression | MAE, MSE, RMSE, R² |
| Classification (AQI binned into 6 CPCB categories) | Accuracy, Precision, Recall, F1 |

> Accuracy/Precision/Recall are classification metrics. Since AQI is continuous, actual
> and predicted values are converted to categories (Good, Satisfactory, Moderate, Poor,
> Very Poor, Severe) before calculating them (weighted average).

## Folder structure
```
aqi_project/
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── README.md
├── .streamlit/config.toml
├── data/
│   ├── raw/city_day.csv         # dataset (auto-generated if missing)
│   └── processed/clean_data.csv
├── models/best_model.joblib     # saved best pipeline
├── reports/                     # metrics.json, model_comparison.csv, ...
└── src/
    ├── config.py                # paths, features, AQI categories
    ├── data_generator.py        # synthetic dataset (CPCB formula)
    ├── preprocess.py            # load / clean / split
    ├── evaluate.py              # all metrics
    └── train.py                 # trains 5 regressors, saves best
```

## Run
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python -m src.train            # optional - the app trains automatically if needed
streamlit run app.py
```

## Using the real dataset
Download **"Air Quality Data in India (2015-2020)"** `city_day.csv` from Kaggle and either
place it in `data/raw/city_day.csv` or upload it from the dashboard sidebar, then retrain.

## Models
Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting — best chosen by R².
