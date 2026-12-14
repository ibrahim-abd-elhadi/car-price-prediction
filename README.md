# 🚗 Used Car & Bike Price Prediction

[![CI](https://github.com/ibrahim-abd-elhadi/car-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/ibrahim-abd-elhadi/car-price-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-orange)
![License](https://img.shields.io/badge/license-MIT-green)

Predicting the resale price of used cars and two-wheelers from CarDekho listings. The main result comes from **framing the problem with domain knowledge**: instead of predicting the price, the model predicts **how much of its new price a vehicle has kept**, then multiplies back.

| | Price target (baseline) | **Depreciation target (this project)** |
|---|:---:|:---:|
| Best CV R² (5×5 repeated K-fold) | 0.931 | **0.970** |
| Hold-out R² | 0.931 | **0.987** |
| Hold-out MAE | 0.83 lakh | **0.43 lakh** |
| Hold-out MAPE | 24.6% | **11.8%** |

<p align="center"><img src="reports/figures/model_comparison.png" width="85%" alt="Depreciation target beats price target for every algorithm"></p>

## Why modelling depreciation works

Prices in this dataset span **three orders of magnitude**, from a ₹10,000 scooter to a ₹35 lakh SUV. Tree ensembles cannot predict above the highest price they were trained on, so whenever an expensive car lands in a validation fold, the log-price models fail badly (R² standard deviation ≈ 0.13).

The **retained-value ratio** (`selling price / new price`) is different. It decays smoothly with age and looks alike for every price segment:

<p align="center"><img src="reports/figures/depreciation_curve.png" width="95%" alt="Depreciation curve"></p>

| Age (years) | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| Median value retained | 91% | 80% | 72% | 61% | 54% | 49% | 48% | 38% |

`DepreciationRegressor` ([src/car_price/model.py](src/car_price/model.py)) is a scikit-learn-compatible estimator. It fits any regressor on `log(selling / present price)` and predicts `present price × exp(ŷ)`. With it, **every algorithm improves**, and gradient boosting goes from R² 0.895 ± 0.117 to **0.970 ± 0.012**.

## Results on the hold-out set

<p align="center"><img src="reports/figures/holdout_performance.png" width="100%" alt="Actual vs predicted and relative errors"></p>
<p align="center"><img src="reports/figures/feature_importance.png" width="70%" alt="What drives depreciation"></p>

**Age** is by far the main driver of depreciation, followed by mileage, the original price segment and fuel type. Once those are known, transmission, seller type and the number of previous owners add almost nothing.

## What changed from the first version

| Issue in v1 | Fix |
|---|---|
| `model.fit(xtest, ytest)`: the model was **trained on the test set** | strict train / hold-out split |
| `MinMaxScaler` fitted on the full dataset before splitting (leakage) | all preprocessing inside a scikit-learn `Pipeline` |
| One linear model, one random split, R² only | 8 model/target combinations, 5×5 repeated CV, R², MAE, RMSE and MAPE |
| Cars and motorbikes mixed without distinction | `Vehicle_Type` feature (two-wheelers are listed by brand name) |
| Exact duplicate rows | dropped |

## Quick start

```bash
git clone https://github.com/ibrahim-abd-elhadi/car-price-prediction.git
cd car-price-prediction
pip install -r requirements.txt

python src/car_price/train.py       # CV comparison, hold-out evaluation, figures, saved model
pytest -q                           # tests
streamlit run app/streamlit_app.py  # interactive price estimator
```

## Project structure

```
├── app/streamlit_app.py           # price estimator: shows the price and the share of value retained
├── data/car_data.csv              # 301 CarDekho listings
├── models/                        # trained model + metrics.json
├── notebooks/car_price_analysis.ipynb   # EDA → depreciation insight → model comparison → evaluation
├── reports/figures/
├── src/car_price/
│   ├── data.py                    # loading, de-duplication, Age and Vehicle_Type features
│   ├── model.py                   # preprocessing + DepreciationRegressor
│   └── train.py                   # comparison, evaluation and persistence
└── tests/
```

## Limitations

299 listings from a single marketplace and year, with no information about condition, location or trim level. Percentage errors are largest on very cheap two-wheelers, where a ₹10,000 miss is a big share of the price.

## Author

**Ibrahim Abd-Elhady** · [GitHub](https://github.com/ibrahim-abd-elhadi) · [LinkedIn](https://www.linkedin.com/in/ibrahim-abd-elhady)
