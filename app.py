"""Interactive Streamlit dashboard for Seattle historical weather and forecasts."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from weather_project import (
    classify_weather,
    evaluate_forecasters,
    forecast_future,
    load_weather_data,
    seasonal_decomposition,
    seasonal_temperature_test,
)

st.set_page_config(page_title="Seattle Weather Analytics", page_icon="🌦️", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def get_data():
    return load_weather_data()


@st.cache_data(show_spinner="Evaluating chronological holdout models...")
def get_forecast_results():
    return evaluate_forecasters(get_data())


@st.cache_data(show_spinner="Evaluating weather classification...")
def get_classification_results():
    return classify_weather(get_data())


data = get_data()
st.title("🌦️ Seattle Weather Analytics")
st.caption(
    f"Historical daily observations · {data['date'].min():%b %Y}–{data['date'].max():%b %Y} · "
    "Seattle, Washington"
)

page = st.sidebar.radio(
    "Dashboard",
    ["Overview", "Historical Analysis", "Weather Insights", "Forecast", "Model Performance"],
)

if page == "Overview":
    st.header("At a glance")
    columns = st.columns(4)
    columns[0].metric("Observation days", f"{len(data):,}")
    columns[1].metric("Average high", f"{data['temp_max'].mean():.1f} °C")
    columns[2].metric("Average low", f"{data['temp_min'].mean():.1f} °C")
    columns[3].metric("Rainfall total", f"{data['precipitation'].sum():,.1f} mm")

    first, second = st.columns(2)
    monthly = data.set_index("date").resample("MS").agg(
        max_temperature=("temp_max", "mean"),
        precipitation=("precipitation", "sum"),
    )
    with first:
        st.subheader("Monthly average maximum temperature")
        st.line_chart(monthly["max_temperature"], y_label="Temperature (°C)")
    with second:
        st.subheader("Weather observations")
        counts = data["weather"].value_counts().rename_axis("Weather").rename("Days")
        st.bar_chart(counts)
    st.info("This project analyzes historical observations; its model estimates are not official forecasts.")

elif page == "Historical Analysis":
    st.header("Historical weather patterns")
    start, end = st.slider(
        "Select date range",
        min_value=data["date"].min().date(),
        max_value=data["date"].max().date(),
        value=(data["date"].min().date(), data["date"].max().date()),
    )
    selected = data[data["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    temperature = selected.set_index("date")[["temp_max", "temp_min"]]
    st.subheader("Daily maximum and minimum temperatures")
    st.line_chart(temperature, y_label="Temperature (°C)")
    monthly = selected.set_index("date").resample("MS")["precipitation"].sum()
    st.subheader("Monthly precipitation")
    st.bar_chart(monthly, y_label="Precipitation (mm)")
    left, right = st.columns(2)
    with left:
        st.subheader("Wind speed distribution")
        fig, ax = plt.subplots()
        sns.histplot(selected["wind"], bins=25, kde=True, ax=ax)
        ax.set_xlabel("Wind speed (m/s)")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Daily temperature range")
        st.line_chart(selected.set_index("date")["temp_range"], y_label="Temperature range (°C)")

elif page == "Weather Insights":
    st.header("Seasonality and relationships")
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    seasonal = data.groupby("season").agg(
        mean_max=("temp_max", "mean"),
        mean_min=("temp_min", "mean"),
        mean_precipitation=("precipitation", "mean"),
        mean_wind=("wind", "mean"),
        days=("date", "size"),
    ).reindex(season_order)
    st.subheader("Seasonal summaries")
    st.dataframe(seasonal.style.format("{:.2f}"))
    test = seasonal_temperature_test(data)
    st.write(
        f"One-way ANOVA for seasonal maximum temperatures: "
        f"F = {test['F-statistic']:.2f}, p = {test['p-value']:.3g}."
    )
    st.caption("A small p-value is evidence that at least one seasonal mean differs; it does not identify which pairs differ.")
    st.subheader("Correlations between numeric measurements")
    numeric = data[["precipitation", "temp_max", "temp_min", "wind"]]
    fig, ax = plt.subplots()
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Additive yearly seasonal decomposition")
    decomposition = seasonal_decomposition(data)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    decomposition.trend.plot(ax=axes[0], title="Trend")
    decomposition.seasonal.iloc[:730].plot(ax=axes[1], title="Seasonal component (first two years)")
    decomposition.resid.plot(ax=axes[2], title="Residual")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

elif page == "Forecast":
    st.header("Temperature forecast")
    st.warning(
        "Estimates are model demonstrations trained on historical Seattle data, not official or "
        "real-time forecasts. Uncertainty grows with forecast horizon."
    )
    model_name = st.selectbox("Forecast model", ["Random Forest", "Linear Regression", "ARIMA", "SARIMA"])
    horizon = st.slider("Days ahead", min_value=1, max_value=30, value=7)
    if st.button("Generate forecast", type="primary"):
        with st.spinner(f"Fitting {model_name} on historical data..."):
            forecast = forecast_future(data, model_name, horizon)
        st.dataframe(forecast.set_index("date").style.format("{:.1f}"), use_container_width=True)
        history = data.set_index("date")["temp_max"].tail(90)
        chart = pd.concat([
            history.rename("Observed maximum (°C)"),
            forecast.set_index("date")["predicted_temp_max"].rename("Predicted maximum (°C)"),
        ])
        st.line_chart(chart)

elif page == "Model Performance":
    st.header("Chronological holdout evaluation")
    st.caption(
        "The first 80% of dates are used for training and the latest 20% for testing. "
        "All models forecast from the same origin; regression models recursively use their own "
        "predictions rather than observed holdout temperatures."
    )
    results = get_forecast_results()
    metrics = pd.DataFrame({name: result["metrics"] for name, result in results.items()}).T
    st.subheader("Maximum temperature forecasting")
    st.dataframe(metrics.style.format("{:.3f}"))
    st.caption("MAPE excludes any test days whose observed maximum is exactly zero.")
    selected_model = st.selectbox("Inspect holdout predictions", list(results))
    result = results[selected_model]
    comparison = pd.DataFrame(
        {"Observed": result["actual"], "Predicted": result["predicted"]},
        index=result["dates"],
    )
    st.line_chart(comparison)

    st.subheader("Same-day weather classification")
    st.caption(
        "This is classification of a day's observed weather label from that same day's measured "
        "precipitation, temperatures, wind, and month. It is not a future weather-category forecast."
    )
    classification = get_classification_results()
    st.dataframe(pd.Series(classification["metrics"], name="Score").to_frame().style.format("{:.3f}"))
    labels = classification["labels"]
    matrix = pd.DataFrame(
        classification["confusion_matrix"],
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels],
    )
    st.dataframe(matrix)
    st.write("Feature importance")
    st.bar_chart(classification["feature_importance"])
