"""Reusable data loading, statistical analysis, and modelling for Seattle weather."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "seattle-weather.csv"
REQUIRED_COLUMNS = ("date", "precipitation", "temp_max", "temp_min", "wind", "weather")
NUMERIC_COLUMNS = ("precipitation", "temp_max", "temp_min", "wind")
SEASONS = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


def load_weather_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the daily observations, returning dates in ascending order."""
    data = pd.read_csv(path)
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    data = data.loc[:, REQUIRED_COLUMNS].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise ValueError("Dataset contains invalid or missing dates.")
    if data[list(NUMERIC_COLUMNS) + ["weather"]].isna().any().any():
        raise ValueError("Dataset contains missing measurements or weather labels.")
    if data["date"].duplicated().any():
        raise ValueError("Dataset contains duplicate observation dates.")
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")
    data["weather"] = data["weather"].astype(str).str.strip().str.lower()
    if (data["weather"] == "").any():
        raise ValueError("Dataset contains empty weather labels.")
    data = data.sort_values("date").reset_index(drop=True)
    data["month"] = data["date"].dt.month
    data["year"] = data["date"].dt.year
    data["day_of_year"] = data["date"].dt.dayofyear
    data["season"] = data["month"].map(SEASONS)
    data["temp_range"] = data["temp_max"] - data["temp_min"]
    return data


def chronological_split(data: pd.DataFrame, test_fraction: float = 0.2):
    """Split at a date boundary, keeping the latest observations for testing."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    split_at = int(len(data) * (1 - test_fraction))
    if split_at < 1 or split_at >= len(data):
        raise ValueError("Not enough rows to create a chronological train/test split.")
    return data.iloc[:split_at].copy(), data.iloc[split_at:].copy()


def temperature_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create lagged, calendar-aware features for one-day-ahead temperature estimates."""
    frame = data[["date", "temp_max"]].copy()
    dates = pd.to_datetime(frame["date"])
    frame["day_of_year_sin"] = np.sin(2 * np.pi * dates.dt.dayofyear / 365.25)
    frame["day_of_year_cos"] = np.cos(2 * np.pi * dates.dt.dayofyear / 365.25)
    frame["day_of_week"] = dates.dt.dayofweek
    frame["month"] = dates.dt.month
    frame["lag_1"] = frame["temp_max"].shift(1)
    frame["lag_7"] = frame["temp_max"].shift(7)
    frame["lag_30"] = frame["temp_max"].shift(30)
    frame["rolling_mean_7"] = frame["temp_max"].shift(1).rolling(7).mean()
    frame["rolling_mean_30"] = frame["temp_max"].shift(1).rolling(30).mean()
    return frame.dropna().set_index("date")


REGRESSION_FEATURES = (
    "day_of_year_sin", "day_of_year_cos", "day_of_week", "month",
    "lag_1", "lag_7", "lag_30", "rolling_mean_7", "rolling_mean_30",
)


def _regression_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
    }


def _temperature_feature_row(date: pd.Timestamp, prior_values) -> pd.DataFrame:
    previous = np.asarray(prior_values, dtype=float)
    if len(previous) < 30:
        raise ValueError("At least 30 prior daily temperatures are required.")
    return pd.DataFrame([{
        "day_of_year_sin": np.sin(2 * np.pi * date.dayofyear / 365.25),
        "day_of_year_cos": np.cos(2 * np.pi * date.dayofyear / 365.25),
        "day_of_week": date.dayofweek,
        "month": date.month,
        "lag_1": previous[-1],
        "lag_7": previous[-7],
        "lag_30": previous[-30],
        "rolling_mean_7": previous[-7:].mean(),
        "rolling_mean_30": previous[-30:].mean(),
    }], columns=REGRESSION_FEATURES)


def _fit_sarima(series):
    return SARIMAX(
        series,
        order=(1, 1, 0),
        seasonal_order=(1, 0, 0, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=100)


def _forecast_metrics(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    nonzero = actual != 0
    mape = (
        float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)
        if nonzero.any()
        else float("nan")
    )
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE (%)": mape,
    }


def evaluate_forecasters(data: pd.DataFrame, test_fraction: float = 0.2) -> dict:
    """Compare regression and time-series baselines using a chronological holdout."""
    features = temperature_features(data)
    split_index = int(len(data) * (1 - test_fraction))
    split_date = pd.Timestamp(data.iloc[split_index]["date"])
    train_features = features.loc[features.index < split_date]
    test_features = features.loc[features.index >= split_date]
    if train_features.empty or test_features.empty:
        raise ValueError("The chronological split leaves no usable forecast examples.")

    actual = test_features["temp_max"].to_numpy()
    results = {}
    models = _regression_models()
    for name, model in models.items():
        model.fit(train_features[list(REGRESSION_FEATURES)], train_features["temp_max"])
        prior_values = data.loc[data["date"] < split_date, "temp_max"].to_list()
        predicted = []
        for date in test_features.index:
            row = _temperature_feature_row(date, prior_values)
            prediction = float(model.predict(row)[0])
            predicted.append(prediction)
            prior_values.append(prediction)
        results[name] = {
            "metrics": _forecast_metrics(actual, predicted),
            "dates": test_features.index,
            "actual": actual,
            "predicted": predicted,
        }

    training_series = data.iloc[:split_index].set_index("date")["temp_max"].asfreq("D")
    if training_series.isna().any():
        raise ValueError("ARIMA models require a complete daily date sequence.")
    for name, fit in (
        ("ARIMA", ARIMA(training_series, order=(1, 0, 1)).fit()),
        ("SARIMA", _fit_sarima(training_series)),
    ):
        predicted = np.asarray(fit.forecast(steps=len(actual)), dtype=float)
        results[name] = {
            "metrics": _forecast_metrics(actual, predicted),
            "dates": test_features.index,
            "actual": actual,
            "predicted": predicted,
        }
    return results


def forecast_future(data: pd.DataFrame, model_name: str, horizon: int) -> pd.DataFrame:
    """Forecast future daily maximum temperatures from the full historical series."""
    if horizon < 1 or horizon > 365:
        raise ValueError("Forecast horizon must be between 1 and 365 days.")
    history = data.set_index("date")["temp_max"].asfreq("D")
    if history.isna().any():
        raise ValueError("Forecasting requires a complete daily date sequence.")
    future_dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon)

    if model_name in ("Linear Regression", "Random Forest"):
        model = _regression_models()[model_name]
        features = temperature_features(data)
        model.fit(features[list(REGRESSION_FEATURES)], features["temp_max"])
        values = history.to_list()
        predictions = []
        for date in future_dates:
            row = _temperature_feature_row(date, values)
            prediction = float(model.predict(row)[0])
            predictions.append(prediction)
            values.append(prediction)
    elif model_name == "ARIMA":
        fitted = ARIMA(history, order=(1, 0, 1)).fit()
        predictions = np.asarray(fitted.forecast(steps=horizon), dtype=float).tolist()
    elif model_name == "SARIMA":
        fitted = _fit_sarima(history)
        predictions = np.asarray(fitted.forecast(steps=horizon), dtype=float).tolist()
    else:
        raise ValueError(f"Unknown forecasting model: {model_name}")
    return pd.DataFrame({"date": future_dates, "predicted_temp_max": predictions})


def classify_weather(data: pd.DataFrame, test_fraction: float = 0.2) -> dict:
    """Predict same-day labels from observed measurements using a time-ordered split."""
    train, test = chronological_split(data, test_fraction)
    predictors = ["precipitation", "temp_max", "temp_min", "wind", "month"]
    encoder = LabelEncoder().fit(data["weather"])
    model = _weather_classifier()
    model.fit(train[predictors], encoder.transform(train["weather"]))
    predicted = model.predict(test[predictors])
    actual = encoder.transform(test["weather"])
    labels = np.arange(len(encoder.classes_))
    return {
        "model": model,
        "encoder": encoder,
        "actual": encoder.inverse_transform(actual),
        "predicted": encoder.inverse_transform(predicted),
        "labels": encoder.classes_,
        "metrics": {
            "Accuracy": float(accuracy_score(actual, predicted)),
            "Precision (macro)": float(precision_score(actual, predicted, average="macro", zero_division=0)),
            "Recall (macro)": float(recall_score(actual, predicted, average="macro", zero_division=0)),
            "F1-score (macro)": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        },
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels),
        "feature_importance": pd.Series(model.feature_importances_, index=predictors).sort_values(ascending=False),
    }


def fit_weather_classifier(data: pd.DataFrame):
    """Fit the same-day category classifier on all available labeled observations."""
    predictors = ["precipitation", "temp_max", "temp_min", "wind", "month"]
    encoder = LabelEncoder().fit(data["weather"])
    model = _weather_classifier()
    model.fit(data[predictors], encoder.transform(data["weather"]))
    return model, encoder


def _weather_classifier():
    return RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )


def seasonal_temperature_test(data: pd.DataFrame) -> dict:
    """Compare maximum temperatures across seasons with one-way ANOVA."""
    from scipy.stats import f_oneway

    groups = [
        group["temp_max"].to_numpy()
        for _, group in data.groupby("season", sort=False)
    ]
    statistic, p_value = f_oneway(*groups)
    return {"F-statistic": float(statistic), "p-value": float(p_value)}


def seasonal_decomposition(data: pd.DataFrame):
    """Return additive trend, yearly seasonal pattern, and residual series."""
    series = data.set_index("date")["temp_max"].asfreq("D")
    if series.isna().any():
        raise ValueError("Seasonal decomposition requires a complete daily date sequence.")
    return seasonal_decompose(series, model="additive", period=365)
