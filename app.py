"""Streamlit dashboard - Air Quality Index prediction using Regressors.
Run:  streamlit run app.py"""
import json
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.evaluate import to_category

st.set_page_config(page_title="AQI Predictor", page_icon="🌫️", layout="wide")


# ---------------------------------------------------------------- helpers
@st.cache_data
def load_data():
    return pd.read_csv(C.DATA_PROCESSED, parse_dates=["Date"])


@st.cache_resource
def load_model():
    return joblib.load(C.MODEL_PATH)


def artifacts_ready():
    return all(p.exists() for p in [C.MODEL_PATH, C.METRICS_PATH, C.DATA_PROCESSED])


def run_training():
    from src.train import main
    main()
    st.cache_data.clear()
    st.cache_resource.clear()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🌫️ AQI Predictor")
page = st.sidebar.radio("Navigate", ["🏠 Overview", "📊 Data Explorer",
                                     "🎯 Model Performance", "🔮 Predict AQI"])

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset")
up = st.sidebar.file_uploader("Upload city_day.csv (optional)", type="csv")
if up is not None and st.sidebar.button("Use uploaded file & retrain"):
    C.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    C.DATA_RAW.write_bytes(up.getvalue())
    with st.spinner("Training models..."):
        run_training()
    st.sidebar.success("Retrained!")
if st.sidebar.button("Retrain on current data"):
    with st.spinner("Training models..."):
        run_training()
    st.sidebar.success("Done!")

if not artifacts_ready():
    st.warning("No trained model found yet. Training now (first run only)...")
    with st.spinner("Generating data and training models..."):
        run_training()
    st.rerun()

df = load_data()
model = load_model()
report = json.loads(C.METRICS_PATH.read_text())
m = report["metrics"]
preds = pd.read_csv(C.PREDICTIONS_PATH)
comparison = pd.read_csv(C.COMPARISON_PATH)

# ---------------------------------------------------------------- pages
if page == "🏠 Overview":
    st.title("Air Quality Index Prediction using Regression")
    st.write("Predict the AQI of a city from pollutant concentrations using machine "
             "learning regressors, and evaluate with both regression and "
             "classification metrics.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Cities", df["City"].nunique())
    c3.metric("Best model", report["best_model"])
    c4.metric("R² score", f"{m['R2']:.4f}")
    st.subheader("AQI categories (CPCB)")
    cols = st.columns(6)
    ranges = ["0-50", "51-100", "101-200", "201-300", "301-400", "401+"]
    for col, lab, rg in zip(cols, C.AQI_LABELS, ranges):
        col.markdown(f"<div style='background:{C.AQI_COLORS[lab]};padding:10px;"
                     f"border-radius:8px;text-align:center;color:#000'>"
                     f"<b>{lab}</b><br>{rg}</div>", unsafe_allow_html=True)
    st.subheader("Workflow")
    st.markdown("1. Load & clean data → 2. Median imputation + scaling → "
                "3. Train 5 regressors → 4. Pick best by R² → 5. Evaluate → 6. Predict")

elif page == "📊 Data Explorer":
    st.title("Data Explorer")
    cities = st.multiselect("Cities", sorted(df["City"].unique()),
                            default=sorted(df["City"].unique())[:3])
    d = df[df["City"].isin(cities)] if cities else df
    st.plotly_chart(px.line(d.sort_values("Date"), x="Date", y="AQI", color="City",
                            title="AQI over time"), width="stretch")
    a, b = st.columns(2)
    avg = df.groupby("City")["AQI"].mean().sort_values().reset_index()
    a.plotly_chart(px.bar(avg, x="AQI", y="City", orientation="h",
                          title="Average AQI by city"), width="stretch")
    cat = to_category(df["AQI"]).value_counts().reindex(C.AQI_LABELS).reset_index()
    cat.columns = ["Category", "Days"]
    b.plotly_chart(px.pie(cat, names="Category", values="Days", color="Category",
                          color_discrete_map=C.AQI_COLORS,
                          title="AQI category share"), width="stretch")
    corr = df[C.POLLUTANTS + ["AQI"]].corr()
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                              title="Correlation heatmap", aspect="auto"),
                    width="stretch")
    with st.expander("Show raw data"):
        st.dataframe(d.head(500))

elif page == "🎯 Model Performance":
    st.title(f"Model Performance — {report['best_model']}")
    st.caption(f"Train rows: {report['n_train']:,} | Test rows: {report['n_test']:,}")

    st.subheader("Classification metrics (AQI category)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['Accuracy']*100:.2f}%")
    c2.metric("Precision", f"{m['Precision']*100:.2f}%")
    c3.metric("Recall", f"{m['Recall']*100:.2f}%")
    c4.metric("F1-score", f"{m['F1']*100:.2f}%")
    st.caption("Accuracy/Precision/Recall are computed after converting actual and "
               "predicted AQI into the 6 CPCB categories (weighted average).")

    st.subheader("Regression metrics")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("MAE", f"{m['MAE']:.3f}")
    r2.metric("MSE", f"{m['MSE']:.3f}")
    r3.metric("RMSE", f"{m['RMSE']:.3f}")
    r4.metric("R²", f"{m['R2']:.4f}")

    st.subheader("Model comparison")
    st.dataframe(comparison.style.format({c: "{:.4f}" for c in comparison.columns[1:]})
                 .highlight_max(subset=["R2", "Accuracy", "Precision", "Recall"], color="#c6efce")
                 .highlight_min(subset=["MAE", "MSE", "RMSE"], color="#c6efce"),
                 width="stretch")
    metric_pick = st.selectbox("Compare models by", comparison.columns[1:])
    st.plotly_chart(px.bar(comparison, x="Model", y=metric_pick, color="Model",
                           text_auto=".3f"), width="stretch")

    a, b = st.columns(2)
    fig = px.scatter(preds, x="Actual", y="Predicted", opacity=0.4,
                     title="Actual vs Predicted AQI")
    lim = [preds.min().min(), preds.max().max()]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect fit",
                             line=dict(dash="dash", color="red")))
    a.plotly_chart(fig, width="stretch")
    preds["Residual"] = preds["Actual"] - preds["Predicted"]
    b.plotly_chart(px.histogram(preds, x="Residual", nbins=50,
                                title="Residual distribution"), width="stretch")

    cm = pd.DataFrame(report["confusion_matrix"]).reindex(C.AQI_LABELS)
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              labels=dict(x="Predicted", y="Actual", color="Count"),
                              title="Confusion matrix (AQI categories)"),
                    width="stretch")
    imp = pd.read_csv(C.IMPORTANCE_PATH)
    st.plotly_chart(px.bar(imp.sort_values("Importance"), x="Importance", y="Feature",
                           orientation="h", title="Feature importance"),
                    width="stretch")

else:  # Predict
    st.title("Predict AQI")
    st.write("Enter pollutant concentrations (µg/m³; CO in mg/m³).")
    med = df[C.FEATURES].median()
    cols = st.columns(4)
    vals = {}
    for i, f in enumerate(C.POLLUTANTS):
        vals[f] = cols[i % 4].number_input(f, min_value=0.0, value=float(round(med[f], 2)),
                                           step=0.5)
    vals["Month"] = cols[0].selectbox("Month", list(range(1, 13)), index=0)
    if st.button("Predict AQI", type="primary"):
        pred = float(model.predict(pd.DataFrame([vals])[C.FEATURES])[0])
        label = str(to_category([pred])[0])
        st.markdown(f"<div style='background:{C.AQI_COLORS[label]};padding:20px;"
                    f"border-radius:12px;text-align:center;color:#000'>"
                    f"<h1 style='margin:0'>{pred:.0f}</h1><h3 style='margin:0'>{label}</h3>"
                    f"</div>", unsafe_allow_html=True)
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=pred,
                          gauge={"axis": {"range": [0, 500]},
                                 "bar": {"color": "black"},
                                 "steps": [{"range": [lo, hi], "color": C.AQI_COLORS[l]}
                                           for lo, hi, l in zip([0, 50, 100, 200, 300, 400],
                                                                [50, 100, 200, 300, 400, 500],
                                                                C.AQI_LABELS)]}))
        st.plotly_chart(gauge, width="stretch")

    st.markdown("---")
    st.subheader("Batch prediction")
    f = st.file_uploader("Upload CSV with pollutant columns", type="csv", key="batch")
    if f:
        b = pd.read_csv(f)
        if "Month" not in b.columns:
            b["Month"] = pd.to_datetime(b["Date"]).dt.month if "Date" in b else 1
        for c in C.FEATURES:
            if c not in b.columns:
                b[c] = float("nan")
        b["Predicted_AQI"] = model.predict(b[C.FEATURES]).round(0)
        b["Category"] = to_category(b["Predicted_AQI"]).astype(str).values
        st.dataframe(b.head(200))
        st.download_button("Download predictions", b.to_csv(index=False), "predictions.csv")
