"""Reusable point estimators and calibration fitting."""

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor

from bondiq.features import (
    BASE_FEATURES,
    ALL_FEATURES,
    HistoricalFeatureStore
)

from bondiq.calibration import (
    conformal_quantile,
    fit_normalized_calibrator
)


TRAIN_END = "2018-01-01"
CALIBRATION_END = "2022-01-01"

ALPHA = 0.1
MIN_MARKET_BONDS = 5

DEFAULT_MODEL = "MarketPersistence"

MODEL_NAMES = (
    "Persistence",
    "HistoricalBoost",
    "MarketPersistence",
    "MarketBoost"
)


def new_boosting_model():

    return HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=15,
        learning_rate=0.05,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )


def predict_prices(features, bundle, model_name):
    """Predict prices using a selected point estimator."""

    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")

    last = features["lag_pr"].to_numpy()

    if model_name == "Persistence":
        return last.astype(float)

    if model_name == "MarketPersistence":
        return (
            last
            + features["market_price_change"].to_numpy()
        )

    columns = (
        BASE_FEATURES
        if model_name == "HistoricalBoost"
        else ALL_FEATURES
    )

    model = bundle["models"][model_name]

    return last + model.predict(
        features[columns]
    )


def fit_models(observations):
    """Fit estimators using training and calibration data only."""

    data = observations.copy()

    data["trd_exctn_dt"] = pd.to_datetime(
        data["trd_exctn_dt"]
    )

    # Remove all development-evaluation outcomes before
    # constructing the training feature store.
    data = data[
        data["trd_exctn_dt"] < CALIBRATION_END
    ].sort_values(
        ["cusip_id", "trd_exctn_dt"]
    ).reset_index(drop=True)

    store = HistoricalFeatureStore(
        observations=data,
        reference=data,
        min_market_bonds=MIN_MARKET_BONDS
    )

    requests = pd.DataFrame({
        "cusip_id": data["cusip_id"],
        "valuation_date": data["trd_exctn_dt"]
    })

    features = store.features(requests)

    features["actual_price"] = (
        data["pr"].to_numpy()
    )

    features = features[
        features["has_history"]
    ].copy()

    features["price_change"] = (
        features["actual_price"]
        - features["lag_pr"]
    )

    train = features[
        features["valuation_date"] < TRAIN_END
    ]

    calibration = features[
        (features["valuation_date"] >= TRAIN_END)
        & (
            features["valuation_date"]
            < CALIBRATION_END
        )
    ]

    if train.empty or calibration.empty:
        raise ValueError(
            "Empty training or calibration partition"
        )

    assert (
        train["valuation_date"].max()
        < calibration["valuation_date"].min()
    )

    bundle = {
        "schema_version": 1,
        "train_end": TRAIN_END,
        "calibration_end": CALIBRATION_END,
        "alpha": ALPHA,
        "default_model": DEFAULT_MODEL,
        "min_market_bonds": MIN_MARKET_BONDS,
        "base_features": BASE_FEATURES.copy(),
        "all_features": ALL_FEATURES.copy(),
        "training_rows": len(train),
        "calibration_rows": len(calibration),
        "models": {},
        "quantiles": {},
        "global_quantiles": {}
    }

    feature_sets = {
        "HistoricalBoost": BASE_FEATURES,
        "MarketBoost": ALL_FEATURES
    }

    for name, columns in feature_sets.items():

        model = new_boosting_model()

        model.fit(
            train[columns],
            train["price_change"]
        )

        bundle["models"][name] = model

    actual = calibration[
        "actual_price"
    ].to_numpy()

    scales = np.sqrt(
        calibration["days_since_trade"].to_numpy(
            dtype=float
        )
    )

    # Calibrate each model separately.
    for name in MODEL_NAMES:

        predicted = predict_prices(
            calibration,
            bundle,
            name
        )

        residuals = np.abs(
            actual - predicted
        )

        bundle["quantiles"][name] = (
            fit_normalized_calibrator(
                residuals,
                scales,
                alpha=ALPHA
            )
        )

        bundle["global_quantiles"][name] = (
            conformal_quantile(
                residuals,
                alpha=ALPHA
            )
        )

    return bundle
