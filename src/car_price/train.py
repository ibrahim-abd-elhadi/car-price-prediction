"""Compare regressors with repeated K-fold CV, evaluate on a hold-out set and save the best model.

    python src/car_price/train.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")  # also silences CV worker processes
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RepeatedKFold, cross_validate, train_test_split
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from car_price.data import ROOT, load_dataset  # noqa: E402
from car_price.model import DepreciationRegressor, log_price_model  # noqa: E402

SEED = 42
FIG_DIR = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "models"


def candidate_models() -> dict:
    gbr = dict(n_estimators=600, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=SEED)
    xgb = dict(n_estimators=800, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8,
               random_state=SEED, n_jobs=1)
    rf = dict(n_estimators=500, random_state=SEED, n_jobs=1)
    models = {}
    for target, wrap in [("log price", log_price_model), ("depreciation", DepreciationRegressor)]:
        models[("Linear Regression", target)] = wrap(LinearRegression(), scale=True)
        models[("Random Forest", target)] = wrap(RandomForestRegressor(**rf))
        models[("Gradient Boosting", target)] = wrap(GradientBoostingRegressor(**gbr))
        models[("XGBoost", target)] = wrap(XGBRegressor(**xgb))
    return models


def compare(X, y) -> pd.DataFrame:
    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error",
               "mape": "neg_mean_absolute_percentage_error"}
    rows = []
    for (name, target), model in candidate_models().items():
        s = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "model": name, "target": target,
            "r2": s["test_r2"].mean(), "r2_std": s["test_r2"].std(),
            "mae": -s["test_mae"].mean(), "rmse": -s["test_rmse"].mean(),
            "mape": -s["test_mape"].mean(),
        })
    return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)


def evaluate(y_true, y_pred) -> dict:
    return {
        "r2": r2_score(y_true, y_pred),
        "mae_lakh": mean_absolute_error(y_true, y_pred),
        "rmse_lakh": root_mean_squared_error(y_true, y_pred),
        "mape": mean_absolute_percentage_error(y_true, y_pred),
    }


def save_figures(model, X_test, y_test, y_pred, comparison) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    lim = [0, max(y_test.max(), y_pred.max()) * 1.05]
    colors = X_test["Vehicle_Type"].map({"Car": "#4C72B0", "Two-wheeler": "#DD8452"})
    axes[0].scatter(y_test, y_pred, c=colors, alpha=0.8, edgecolor="white")
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set(xlim=lim, ylim=lim, xlabel="actual price (lakh ₹)", ylabel="predicted price (lakh ₹)",
                title=f"Hold-out: actual vs predicted (R² = {r2_score(y_test, y_pred):.3f})")
    resid_pct = (y_pred - y_test) / y_test * 100
    axes[1].scatter(y_test, resid_pct, c=colors, alpha=0.8, edgecolor="white")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set(xscale="log", xlabel="actual price (lakh ₹, log scale)", ylabel="error (%)",
                title="Relative error by price level")
    for label, c in [("Car", "#4C72B0"), ("Two-wheeler", "#DD8452")]:
        axes[1].scatter([], [], c=c, label=label)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "holdout_performance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    pivot = comparison.pivot(index="model", columns="target", values="r2").sort_values("depreciation")
    err = comparison.pivot(index="model", columns="target", values="r2_std").loc[pivot.index]
    yy = np.arange(len(pivot))
    for off, target, color in [(-0.2, "log price", "#C44E52"), (0.2, "depreciation", "#4C72B0")]:
        # R² cannot exceed 1, so the upper whisker is capped there.
        xerr = np.vstack([err[target], np.minimum(err[target], 1 - pivot[target])])
        ax.barh(yy + off, pivot[target], height=0.38, xerr=xerr, color=color, capsize=3,
                label=f"target: {target}")
        for yi, v, e in zip(yy, pivot[target], err[target]):
            ax.text(min(v + e, 1.0) + 0.006, yi + off, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(yy, pivot.index)
    ax.set(xlim=(0.6, 1.05), xlabel="R² (5×5 repeated K-fold CV, mean ± sd)",
           title="Modelling depreciation beats modelling price, for every algorithm")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Explain the depreciation model itself: which features decide how much value a vehicle keeps?
    retained = np.log(y_test / X_test["Present_Price"])
    imp = permutation_importance(model.pipeline_, X_test, retained, n_repeats=30, random_state=SEED, scoring="r2")
    order = imp.importances_mean.argsort()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(X_test.columns[order], imp.importances_mean[order], xerr=imp.importances_std[order],
            color="#55A868", capsize=3)
    ax.set(xlabel="drop in R² of log(retained value) when the feature is shuffled",
           title="What drives depreciation (permutation importance, hold-out)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=X["Vehicle_Type"]
    )
    comparison = compare(X_train, y_train)
    print("== 5x5 repeated K-fold CV on the training split")
    print(comparison.round(4).to_string(index=False))

    best_key = (comparison.loc[0, "model"], comparison.loc[0, "target"])
    best_name = f"{best_key[0]} ({best_key[1]} target)"
    model = candidate_models()[best_key].fit(X_train, y_train)
    y_pred = model.predict(X_test)
    holdout = evaluate(y_test, y_pred)
    print(f"\n== Hold-out ({best_name})\n" + json.dumps({k: round(v, 4) for k, v in holdout.items()}, indent=2))

    baseline = candidate_models()[("Linear Regression", "log price")].fit(X_train, y_train)
    baseline_metrics = evaluate(y_test, baseline.predict(X_test))

    save_figures(model, X_test, y_test, y_pred, comparison)
    final = candidate_models()[best_key].fit(X, y)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final, "name": best_name}, MODELS_DIR / "model.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps({
        "best_model": best_name,
        "cv_comparison": comparison.round(4).to_dict(orient="records"),
        "holdout": {k: round(v, 4) for k, v in holdout.items()},
        "holdout_linear_baseline": {k: round(v, 4) for k, v in baseline_metrics.items()},
        "n_train": len(X_train), "n_test": len(X_test),
    }, indent=2))


if __name__ == "__main__":
    main()
