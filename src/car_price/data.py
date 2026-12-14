"""Data loading and feature engineering for the CarDekho used-vehicle dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "car_data.csv"
TARGET = "Selling_Price"
# Listings were scraped in 2019; the newest model year in the data is 2018.
REFERENCE_YEAR = 2019

TWO_WHEELER_BRANDS = (
    "Activa", "Bajaj", "Hero", "Honda Activa", "Honda CB", "Honda Dream", "Honda Karizma", "Hyosung",
    "KTM", "Mahindra Mojo", "Royal Enfield", "Suzuki Access", "TVS", "UM ", "Yamaha",
)

NUMERIC = ["Age", "Present_Price", "Kms_Driven", "Owner"]
CATEGORICAL = ["Fuel_Type", "Seller_Type", "Transmission", "Vehicle_Type"]
FEATURES = NUMERIC + CATEGORICAL


def vehicle_type(name: str) -> str:
    """CarDekho mixes cars and two-wheelers. Bikes are listed by brand, cars by model name."""
    return "Two-wheeler" if name.strip().startswith(TWO_WHEELER_BRANDS) else "Car"


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Age"] = REFERENCE_YEAR - out["Year"]
    if "Car_Name" in out:
        out["Vehicle_Type"] = out["Car_Name"].map(vehicle_type)
    return out


def load_dataset(path: str | Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = add_features(load_raw(path))
    return df[FEATURES], df[TARGET]

