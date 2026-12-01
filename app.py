import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from datetime import timedelta

st.set_page_config(page_title="EpiDash | Disease Surveillance", page_icon="🧬", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/synthetic_surveillance.csv", parse_dates=["date"])

@st.cache_resource
def train_model(data):
    daily = data.groupby(["date","district","disease"], as_index=False)["cases"].sum()
    daily = daily.sort_values("date")
    daily["day_of_year"] = daily["date"].dt.dayofyear
    daily["month"] = daily["date"].dt.month
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["lag_7"] = daily.groupby(["district","disease"])["cases"].shift(7)
    daily["rolling_7"] = daily.groupby(["district","disease"])["cases"].transform(lambda s: s.shift(1).rolling(7).mean())
    daily = daily.dropna()
    features = ["day_of_year","month","day_of_week","lag_7","rolling_7"]
    split = int(len(daily)*0.8)
    model = RandomForestRegressor(n_estimators=80, random_state=42, min_samples_leaf=2)
    model.fit(daily.iloc[:split][features], daily.iloc[:split]["cases"])
    preds = model.predict(daily.iloc[split:][features])
    mae = mean_absolute_error(daily.iloc[split:]["cases"], preds)
    return model, mae

data = load_data()
st.title("🧬 EPIDASH")
st.subheader("AI-Powered Epidemiological Disease Surveillance, Prediction and Analytics System")
st.caption("Academic demonstration using synthetic data — not a clinical or official public-health system.")

with st.sidebar:
    st.header("Filters")
    districts = ["All"] + sorted(data["district"].unique().tolist())
    diseases = ["All"] + sorted(data["disease"].unique().tolist())
    district = st.selectbox("District", districts)
    disease = st.selectbox("Disease", diseases)
    min_date, max_date = data["date"].min().date(), data["date"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

filtered = data.copy()
if district != "All": filtered = filtered[filtered.district == district]
if disease != "All": filtered = filtered[filtered.disease == disease]
if isinstance(date_range, tuple) and len(date_range) == 2:
    filtered = filtered[(filtered.date.dt.date >= date_range[0]) & (filtered.date.dt.date <= date_range[1])]

latest = filtered["date"].max()
total_cases = int(filtered["cases"].sum()) if not filtered.empty else 0
active_districts = filtered.loc[filtered.cases > 0, "district"].nunique() if not filtered.empty else 0
avg_cases = round(filtered.groupby("date")["cases"].sum().mean(), 1) if not filtered.empty else 0
c1,c2,c3,c4 = st.columns(4)
c1.metric("Reported demo cases", f"{total_cases:,}")
c2.metric("Districts represented", active_districts)
c3.metric("Average daily cases", avg_cases)
c4.metric("Latest data date", str(latest.date()) if pd.notna(latest) else "—")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🦠 Disease analysis", "🤖 Forecast", "🚨 Alert centre"])
with tab1:
    st.markdown("### Case trends")
    if not filtered.empty:
        trend = filtered.groupby("date", as_index=False)["cases"].sum()
        st.plotly_chart(px.line(trend, x="date", y="cases", title="Daily reported cases"), use_container_width=True)
        by_district = filtered.groupby("district", as_index=False)["cases"].sum().sort_values("cases", ascending=False)
        st.plotly_chart(px.bar(by_district, x="district", y="cases", title="Cases by district"), use_container_width=True)
    else: st.info("No records match these filters.")

with tab2:
    st.markdown("### Disease distribution")
    if not filtered.empty:
        dist = filtered.groupby("disease", as_index=False)["cases"].sum()
        left,right = st.columns(2)
        left.plotly_chart(px.pie(dist, names="disease", values="cases", hole=.4), use_container_width=True)
        right.plotly_chart(px.bar(dist.sort_values("cases", ascending=False), x="disease", y="cases"), use_container_width=True)
        st.dataframe(dist.sort_values("cases", ascending=False), use_container_width=True, hide_index=True)

with tab3:
    st.markdown("### Short-term case forecasting")
    st.write("A Random Forest regression model learns from recent case counts and calendar features.")
    if st.button("Train forecasting model"):
        with st.spinner("Training model..."):
            model, mae = train_model(data)
            st.session_state["model_ready"] = True
            st.session_state["model_mae"] = mae
        st.success(f"Model trained. Holdout MAE: {mae:.2f} cases/day (synthetic demo data).")
    if st.session_state.get("model_ready"):
        st.metric("Holdout mean absolute error", f'{st.session_state["model_mae"]:.2f}')
        st.info("Forecasting is included as a baseline prototype. A production model needs validated, timely, location-specific surveillance data.")
    else:
        st.info("Select “Train forecasting model” to fit the baseline model.")

with tab4:
    st.markdown("### Rule-based unusual increase screening")
    st.write("Flags district–disease combinations whose recent 7-day average is notably above their preceding 28-day average.")
    daily = data.groupby(["date","district","disease"], as_index=False)["cases"].sum().sort_values("date")
    end = daily["date"].max()
    recent = daily[daily.date > end - pd.Timedelta(days=7)].groupby(["district","disease"])["cases"].mean().rename("recent_7d")
    baseline = daily[(daily.date <= end - pd.Timedelta(days=7)) & (daily.date > end - pd.Timedelta(days=35))].groupby(["district","disease"])["cases"].mean().rename("prior_28d")
    alerts = pd.concat([recent, baseline], axis=1).fillna(0).reset_index()
    alerts["change_pct"] = np.where(alerts.prior_28d > 0, (alerts.recent_7d-alerts.prior_28d)/alerts.prior_28d*100, 0)
    alerts = alerts[(alerts.recent_7d >= 5) & (alerts.change_pct >= 50)].sort_values("change_pct", ascending=False)
    if alerts.empty: st.success("No combinations crossed the demonstration alert threshold.")
    else:
        st.warning(f"{len(alerts)} potential signal(s) require human review.")
        st.dataframe(alerts.round(1), use_container_width=True, hide_index=True)

st.divider()
st.caption("EPIDASH prototype • Synthetic data • Alerts are screening signals, not confirmed outbreaks or diagnoses.")
