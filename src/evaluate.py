import pandas as pd
from joblib import load
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.preprocess import split_features_target


def evaluate_model(
    model_path,
    test_path="experiments/clean_split/test.csv"
):
    """Evaluate a saved model on untouched test data."""

    # Load test dataset
    data = pd.read_csv(test_path)
    X_test, y_test = split_features_target(data)

    # Load saved model
    model = load(model_path)

    # Generate predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(y_test, probabilities)
    }

    print("\n========== MODEL EVALUATION ==========")

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    return metrics


if __name__ == "__main__":
    evaluate_model(
        model_path=(
            "experiments/hyperparameter_tuning/models/"
            "tuned_random_forest_full_train_pipeline.pkl"
        )
    )
