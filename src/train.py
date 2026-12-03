"""Train several regressors, compare them and save the best one.
Run:  python -m src.train"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from src import config as C
from src.data_generator import generate
from src.preprocess import get_clean_data, split
from src.evaluate import all_metrics, confusion


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=C.RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=200, n_jobs=-1,
                                               random_state=C.RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.08,
                                                       max_depth=4, random_state=C.RANDOM_STATE),
    }


def build_pipeline(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("model", model)])


def main():
    if not C.DATA_RAW.exists():
        C.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(C.DATA_RAW, index=False)
        print("No dataset found -> generated synthetic data.")

    df = get_clean_data()
    X_train, X_test, y_train, y_test = split(df)
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    results, fitted = [], {}
    for name, model in get_models().items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        preds = pipe.predict(X_test)
        m = all_metrics(y_test, preds)
        results.append({"Model": name, **m})
        fitted[name] = (pipe, preds)
        print(f"{name:20s} R2={m['R2']:.4f} RMSE={m['RMSE']:.2f} Acc={m['Accuracy']:.4f}")

    comp = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)
    best_name = comp.loc[0, "Model"]
    best_pipe, best_pred = fitted[best_name]

    C.MODEL_PATH.parent.mkdir(exist_ok=True)
    C.METRICS_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best_pipe, C.MODEL_PATH)
    comp.to_csv(C.COMPARISON_PATH, index=False)
    pd.DataFrame({"Actual": y_test.values, "Predicted": best_pred}).to_csv(
        C.PREDICTIONS_PATH, index=False)

    est = best_pipe.named_steps["model"]
    imp = getattr(est, "feature_importances_", None)
    if imp is None:
        imp = np.abs(est.coef_)
    pd.DataFrame({"Feature": C.FEATURES, "Importance": imp}).sort_values(
        "Importance", ascending=False).to_csv(C.IMPORTANCE_PATH, index=False)

    out = {"best_model": best_name,
           "metrics": {k: float(v) for k, v in comp.loc[0].items() if k != "Model"},
           "confusion_matrix": confusion(y_test, best_pred).to_dict(),
           "n_train": len(X_train), "n_test": len(X_test)}
    C.METRICS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nBest model: {best_name}\nSaved -> {C.MODEL_PATH}")


if __name__ == "__main__":
    main()
