import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sklearn.linear_model import LinearRegression  # noqa: E402

from car_price.data import FEATURES, add_features, load_dataset, load_raw, vehicle_type  # noqa: E402
from car_price.model import DepreciationRegressor  # noqa: E402


@pytest.mark.parametrize("name,expected", [
    ("Royal Enfield Classic 350", "Two-wheeler"), ("Bajaj Pulsar 150", "Two-wheeler"),
    ("Honda CB Shine", "Two-wheeler"), ("Activa 3g", "Two-wheeler"),
    ("city", "Car"), ("fortuner", "Car"), ("corolla altis", "Car"),
])
def test_vehicle_type(name, expected):
    assert vehicle_type(name) == expected


def test_dataset():
    X, y = load_dataset()
    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == 299  # 301 rows minus 2 exact duplicates
    assert (X["Age"] >= 1).all()
    assert (y > 0).all()


def test_add_features_does_not_mutate():
    raw = load_raw().head()
    before = raw.copy()
    add_features(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_depreciation_regressor_recovers_ratio():
    # If every vehicle sells at exactly 60% of its new price, the model should learn that.
    X, _ = load_dataset()
    y = 0.6 * X["Present_Price"]
    model = DepreciationRegressor(LinearRegression()).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, rtol=1e-6)
    np.testing.assert_allclose(model.retained_value(X), 0.6, rtol=1e-6)


def test_saved_model_quality():
    path = ROOT / "models" / "model.joblib"
    if not path.exists():
        pytest.skip("run python src/car_price/train.py first")
    model = joblib.load(path)["model"]
    X, y = load_dataset()
    pred = model.predict(X)
    assert (pred > 0).all()
    assert np.corrcoef(pred, y)[0, 1] > 0.95


def test_older_vehicle_is_cheaper():
    model = joblib.load(ROOT / "models" / "model.joblib")["model"]
    base = {"Present_Price": 8.0, "Kms_Driven": 30000, "Owner": 0, "Fuel_Type": "Petrol",
            "Seller_Type": "Dealer", "Transmission": "Manual", "Vehicle_Type": "Car"}
    new, old = pd.DataFrame([{**base, "Age": 2}])[FEATURES], pd.DataFrame([{**base, "Age": 10}])[FEATURES]
    assert model.predict(old)[0] < model.predict(new)[0]
