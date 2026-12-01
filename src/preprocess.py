import numpy as np
import pandas as pd

# Expected dataset columns
FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

TARGET_COLUMN = "Class"


def validate_training_data(data):
    """Validate the original training dataset."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if data[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(data[col])
        for col in required_columns
    ):
        raise ValueError("All dataset columns must be numeric.")

    if not set(data[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 and 1.")

    if not np.isfinite(data[required_columns].to_numpy()).all():
        raise ValueError("Dataset contains infinite values.")

    return True


def split_features_target(data):
    """Separate input features and target column."""

    validate_training_data(data)

    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET_COLUMN].copy()

    return X, y


def validate_prediction_data(data):
    """Validate and prepare new transaction data for prediction."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    X = data[FEATURE_COLUMNS].copy()

    if X.isnull().any().any():
        raise ValueError("Input contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(X[col])
        for col in FEATURE_COLUMNS
    ):
        raise ValueError("All input features must be numeric.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Input contains infinite values.")

    return X
