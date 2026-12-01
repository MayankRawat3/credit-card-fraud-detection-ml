import pandas as pd
from joblib import load

from src.preprocess import validate_prediction_data


def predict_transactions(
    data,
    model_path=(
        "experiments/hyperparameter_tuning/models/"
        "tuned_random_forest_full_train_pipeline.pkl"
    )
):
    """Predict fraud labels and probabilities for new transactions."""

    # Validate and prepare input
    X = validate_prediction_data(data)

    # Load saved model
    model = load(model_path)

    # Generate predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    # Prepare results
    results = data.copy()
    results["Prediction"] = predictions
    results["Prediction_Label"] = [
        "Fraud" if value == 1 else "Legitimate"
        for value in predictions
    ]
    results["Fraud_Probability"] = probabilities

    return results


if __name__ == "__main__":
    sample = pd.read_csv(
        "experiments/clean_split/test.csv"
    ).drop(columns=["Class"]).head(5)

    results = predict_transactions(sample)

    print(results[
        ["Prediction", "Prediction_Label", "Fraud_Probability"]
    ].to_string(index=False))
