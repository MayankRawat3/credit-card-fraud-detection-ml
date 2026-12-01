import json
from pathlib import Path

import pandas as pd
from joblib import dump
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from src.preprocess import split_features_target


def train_model(
    data_path="experiments/clean_split/train.csv",
    params_path="experiments/hyperparameter_tuning/best_parameters.json",
    output_path="models/final_random_forest_pipeline.pkl"
):
    """Train and save the final Random Forest pipeline."""

    # Load and validate data
    data = pd.read_csv(data_path)
    X_train, y_train = split_features_target(data)

    # Load selected hyperparameters
    with open(params_path, "r", encoding="utf-8") as file:
        params = json.load(file)

    # Build training pipeline
    pipeline = Pipeline([
        ("smote", SMOTE(random_state=42)),
        ("rf", RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight=params["class_weight"],
            random_state=42,
            n_jobs=2
        ))
    ])

    # Train
    print("Training Random Forest...")
    pipeline.fit(X_train, y_train)

    # Save without overwriting an existing model
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists():
        raise FileExistsError(
            f"Model already exists: {output}. Choose a new output path."
        )

    dump(pipeline, output)

    print("\nTraining completed successfully!")
    print("Training rows:", len(X_train))
    print("Features:", X_train.shape[1])
    print("Model saved:", output)

    return pipeline


if __name__ == "__main__":
    train_model()
