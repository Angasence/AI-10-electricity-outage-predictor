from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "monthly_outage_risk_dataset.csv"

st.set_page_config(
    page_title="AI-10 | Electricity Outage Predictor",
    page_icon="⚡",
    layout="wide",
)

FEATURES = [
    "state", "year", "month", "quarter", "season",
    "previous_month_outage_count", "previous_month_max_duration",
    "previous_month_customer_weighted_hours", "rolling_3_month_outage_count",
]
TARGET = "high_outage_risk"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def train_model(df):
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = RandomForestClassifier(
        n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
    )
    pipe = Pipeline([("preprocessor", pre), ("model", model)])
    pipe.fit(X, y)
    return pipe


def season_for_month(month):
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Spring"
    if month in [6, 7, 8]:
        return "Summer"
    return "Fall"


def risk_message(probability):
    if probability >= 0.70:
        return "HIGH OUTAGE RISK", "The model estimates a high likelihood of an unusually active outage month."
    if probability >= 0.45:
        return "MODERATE OUTAGE RISK", "The model sees meaningful warning signals, but the prediction is not strongly high-risk."
    return "LOW OUTAGE RISK", "The model estimates a lower likelihood of an unusually active outage month."


df = load_data()
model = train_model(df)

st.title("⚡ AI-10 — Electricity Outage Predictor")
st.caption("3MTT Capstone Project • Machine Learning classification system")

with st.sidebar:
    st.header("About the Project")
    st.write(
        "This application uses historical outage patterns to estimate whether a selected state/month is likely to experience high outage activity."
    )
    st.markdown("**Best model:** Random Forest")
    st.markdown("**Primary F1-score:** 91.9%")
    st.markdown("**Chronological F1-score:** 94.9%")
    st.divider()
    st.write("**Important:** This is a predictive demonstration, not an official utility forecast.")

predict_tab, dashboard_tab, about_tab = st.tabs(["🔮 Make a Prediction", "📊 Data Dashboard", "ℹ️ Project Information"])

with predict_tab:
    st.subheader("Predict Monthly Outage Risk")
    st.write("Enter the latest available information. The model uses previous outage history rather than the current month's outcome.")

    col1, col2, col3 = st.columns(3)
    states = sorted(df["state"].dropna().unique().tolist())
    with col1:
        state = st.selectbox("State / Area", states, index=states.index("Alabama") if "Alabama" in states else 0)
    with col2:
        year = st.number_input("Prediction Year", min_value=2014, max_value=2035, value=2026, step=1)
    with col3:
        month = st.selectbox("Prediction Month", list(range(1, 13)), index=0, format_func=lambda x: pd.Timestamp(2026, x, 1).strftime("%B"))

    col1, col2, col3 = st.columns(3)
    with col1:
        previous_count = st.number_input("Previous Month Outage Count", min_value=0.0, value=float(df["previous_month_outage_count"].median()), step=1.0)
    with col2:
        previous_duration = st.number_input("Previous Month Max Duration (hours)", min_value=0.0, value=float(df["previous_month_max_duration"].median()), step=1.0)
    with col3:
        previous_weighted = st.number_input("Previous Month Customer-Weighted Hours", min_value=0.0, value=float(df["previous_month_customer_weighted_hours"].median()), step=10.0)

    rolling = st.number_input("Rolling 3-Month Outage Count", min_value=0.0, value=float(df["rolling_3_month_outage_count"].median()), step=1.0)

    if st.button("⚡ Predict Outage Risk", type="primary", use_container_width=True):
        quarter = ((month - 1) // 3) + 1
        season = season_for_month(month)
        sample = pd.DataFrame([{
            "state": state,
            "year": year,
            "month": month,
            "quarter": quarter,
            "season": season,
            "previous_month_outage_count": previous_count,
            "previous_month_max_duration": previous_duration,
            "previous_month_customer_weighted_hours": previous_weighted,
            "rolling_3_month_outage_count": rolling,
        }])
        probability = float(model.predict_proba(sample)[0, 1])
        prediction = int(model.predict(sample)[0])
        label, explanation = risk_message(probability)

        st.divider()
        result_col, detail_col = st.columns([1, 2])
        with result_col:
            if prediction == 1:
                st.error(f"### {label}")
            else:
                st.success(f"### {label}")
            st.metric("High-risk probability", f"{probability:.1%}")
        with detail_col:
            st.info(explanation)
            st.write(f"**Prediction period:** {pd.Timestamp(year, month, 1).strftime('%B %Y')} • **Location:** {state}")
            st.write("The prediction is based on the trained Random Forest model and the historical feature patterns in the project dataset.")

with dashboard_tab:
    st.subheader("Historical Outage Dataset")
    a, b, c = st.columns(3)
    a.metric("Records", f"{len(df):,}")
    b.metric("States / Areas", f"{df['state'].nunique():,}")
    c.metric("Years", f"{df['year'].min()}–{df['year'].max()}")

    chart_type = st.selectbox("Choose a chart", ["Outages by year", "Average outages by month", "Top 10 states / areas"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    if chart_type == "Outages by year":
        df.groupby("year")["outage_count"].sum().plot(kind="bar", ax=ax)
        ax.set_ylabel("Total outage count")
        ax.set_xlabel("Year")
    elif chart_type == "Average outages by month":
        df.groupby("month")["outage_count"].mean().plot(kind="line", marker="o", ax=ax)
        ax.set_ylabel("Average outage count")
        ax.set_xlabel("Month")
    else:
        top = df.groupby("state")["outage_count"].sum().nlargest(10).sort_values()
        top.plot(kind="barh", ax=ax)
        ax.set_xlabel("Total outage count")
        ax.set_ylabel("State / Area")
    ax.set_title(chart_type)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

with about_tab:
    st.subheader("How the system works")
    st.markdown("""
    **1. Historical data** → monthly state-level outage records are loaded.

    **2. Feature engineering** → time, season and recent outage-history features are prepared.

    **3. Machine learning** → a Random Forest classifier estimates high outage risk.

    **4. Prediction** → the app returns a risk class and probability for the supplied inputs.

    ### Target definition
    `0` = low/normal outage risk month  
    `1` = high outage risk month, defined from the project's median monthly outage-count threshold.

    ### Limitations
    - The dataset is U.S.-based and is not a direct forecast for Nigerian electricity networks.
    - Predictions are dependent on the quality and representativeness of historical data.
    - This is a capstone demonstration and should not be treated as an operational grid-control system.

    ### Future improvements
    - Add live utility/grid data.
    - Incorporate weather and severe-event data.
    - Add regional infrastructure indicators.
    - Deploy scheduled retraining and monitoring.
    - Extend the system to probabilistic multi-month forecasting.
    """)
