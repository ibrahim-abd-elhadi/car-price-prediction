"""Model building blocks: preprocessing and the two target formulations compared in this project."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from car_price.data import CATEGORICAL, NUMERIC


def preprocessor(scale: bool = False) -> ColumnTransformer:
    """log1p on skewed numerics (prices, mileage), optional scaling, one-hot categoricals."""
    num_steps = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def log_price_model(regressor, scale: bool = False) -> TransformedTargetRegressor:
    """Formulation A: predict log(selling price) directly."""
    pipe = Pipeline([("prep", preprocessor(scale)), ("model", regressor)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


class DepreciationRegressor(RegressorMixin, BaseEstimator):
    """Formulation B: predict how much value the vehicle has kept, then scale by its new price.

    target = log(selling_price / present_price)       (log of the retained-value ratio)
    prediction = present_price * exp(model(X))

    A model of this ratio carries over between a 0.5-lakh scooter and a 90-lakh SUV, so tree models no
    longer have to extrapolate to prices they have never seen.
    """

    def __init__(self, regressor=None, scale: bool = False, price_col: str = "Present_Price"):
        self.regressor = regressor
        self.scale = scale
        self.price_col = price_col

    def fit(self, X, y):
        ratio = np.log(np.asarray(y) / X[self.price_col].to_numpy())
        self.pipeline_ = Pipeline([("prep", preprocessor(self.scale)), ("model", clone(self.regressor))])
        self.pipeline_.fit(X, ratio)
        return self

    def predict(self, X):
        return X[self.price_col].to_numpy() * np.exp(self.pipeline_.predict(X))

    def retained_value(self, X):
        """Share of the new price the vehicle is expected to keep (0-1+)."""
        return np.exp(self.pipeline_.predict(X))
