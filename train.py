"""Train and save the Random Forest temperature and weather-label models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from weather_project import (
    REGRESSION_FEATURES,
    fit_weather_classifier,
    load_weather_data,
    temperature_features,
    _regression_models,
)


def main() -> None:
    data = load_weather_data()
    feature_frame = temperature_features(data)
    regressor = _regression_models()["Random Forest"]
    regressor.fit(feature_frame[list(REGRESSION_FEATURES)], feature_frame["temp_max"])
    classifier, encoder = fit_weather_classifier(data)
    output = Path(__file__).resolve().parent / "models"
    output.mkdir(exist_ok=True)
    joblib.dump(
        {
            "temperature_regressor": regressor,
            "weather_classifier": classifier,
            "weather_label_encoder": encoder,
            "temperature_features": list(REGRESSION_FEATURES),
        },
        output / "weather_models.joblib",
    )
    metadata = {
        "training_data": "data/seattle-weather.csv",
        "temperature_target": "next-day temp_max (°C)",
        "classification_target": "same-day observed weather category",
        "training_date_range": [
            data["date"].min().strftime("%Y-%m-%d"),
            data["date"].max().strftime("%Y-%m-%d"),
        ],
        "rows": len(data),
        "classification_labels": encoder.classes_.tolist(),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved trained models to {output}")


if __name__ == "__main__":
    main()
