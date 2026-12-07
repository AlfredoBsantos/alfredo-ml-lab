from pathlib import Path
import json
import joblib
import pandas as pd
from artifacts.ethereum.schema import FEATURE_COLUMNS, build_feature_frame

ROOT = Path(__file__).resolve().parent.parent


def test_iris_artifacts_load_and_predict():
    knn = joblib.load(ROOT / "artifacts" / "iris" / "model-knn.pkl")
    mlp = joblib.load(ROOT / "artifacts" / "iris" / "model-mlp.pkl")
    sample = pd.DataFrame([[4.5, 1.4]], columns=["petal.length", "petal.width"])
    assert len(knn.predict_proba(sample)[0]) == 3
    assert len(mlp.predict_proba(sample)[0]) == 3


def test_housing_artifact_loads_and_predicts():
    model = joblib.load(ROOT / "artifacts" / "housing" / "housing_regression_model.pkl")
    sample = pd.DataFrame(
        [
            {
                "longitude": -122.23,
                "latitude": 37.88,
                "housing_median_age": 35.0,
                "total_rooms": 1500.0,
                "total_bedrooms": 280.0,
                "population": 700.0,
                "households": 260.0,
                "median_income": 6.2,
                "ocean_proximity": "NEAR BAY",
                "rooms_per_household": 1500.0 / 260.0,
                "bedrooms_per_room": 280.0 / 1500.0,
                "population_per_household": 700.0 / 260.0,
            }
        ]
    )
    pred = float(model.predict(sample)[0])
    assert 50_000 <= pred <= 600_000


def test_ethereum_artifact_uses_unified_schema():
    model = joblib.load(ROOT / "artifacts" / "ethereum" / "anomaly_model.joblib")
    assert list(model.feature_names_in_) == FEATURE_COLUMNS
    df = build_feature_frame(
        [{"value": 0.25, "gas_limit": 325000, "priority_fee": 4.5, "input_data_size": 520}]
    )
    pred = int(model.predict(df)[0])
    assert pred in (-1, 1)
    metrics = json.loads((ROOT / "artifacts" / "ethereum" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_samples"] == 1200
