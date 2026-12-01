import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

from src.predict import predict_transactions
from src.preprocess import FEATURE_COLUMNS

# Page Configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Application Title
st.title("💳 Credit Card Fraud Detection System")
st.write("Upload transaction data to detect fraudulent transactions.")

MODEL_PATH = "models/modular_random_forest_pipeline.pkl"

# Upload CSV File
uploaded_file = st.file_uploader(
    "Upload transaction CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"CSV reading failed: {e}")
        st.stop()

    if data.empty:
        st.error("Uploaded CSV file is empty.")
        st.stop()

    st.subheader("Uploaded Dataset")
    st.write("Dataset shape:", data.shape)
    st.dataframe(data.head())

    # Store actual labels if available
    actual_labels = None

    if "Class" in data.columns:
        actual_labels = data["Class"].copy()
        data = data.drop(columns=["Class"])

    # Validate Features
    missing_features = [
        col for col in FEATURE_COLUMNS
        if col not in data.columns
    ]

    if missing_features:
        st.error(f"Missing columns: {missing_features}")
        st.stop()

    data = data[FEATURE_COLUMNS]

    # Validate Input Data
    if data.isnull().any().any():
        st.error("Dataset contains missing values.")
        st.stop()

    if not all(
        pd.api.types.is_numeric_dtype(data[col])
        for col in FEATURE_COLUMNS
    ):
        st.error("All features must be numeric.")
        st.stop()

    # Validate actual labels
    if actual_labels is not None:
        if actual_labels.isnull().any() or not actual_labels.isin([0, 1]).all():
            st.error("Class column must contain only 0 and 1.")
            st.stop()

    # Fraud Detection Button
    if st.button("Detect Fraud"):

        try:
            results = predict_transactions(
                data,
                model_path=MODEL_PATH
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        predictions = results["Prediction"].to_numpy()
        probabilities = results["Fraud_Probability"].to_numpy()

        st.subheader("Detection Results")

        fraud_count = int((predictions == 1).sum())
        legitimate_count = int((predictions == 0).sum())

        col1, col2 = st.columns(2)

        col1.metric("Fraud Transactions", fraud_count)
        col2.metric("Legitimate Transactions", legitimate_count)

        st.dataframe(results)

        # Download Predictions
        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction Results",
            data=csv,
            file_name="fraud_predictions.csv",
            mime="text/csv"
        )

        # Model Performance Evaluation
        if actual_labels is not None:

            y_true = actual_labels.to_numpy()
            y_pred = predictions

            st.header("📊 Model Performance Evaluation")

            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(
                y_true, y_pred, zero_division=0
            )
            recall = recall_score(
                y_true, y_pred, zero_division=0
            )
            f1 = f1_score(
                y_true, y_pred, zero_division=0
            )

            c1, c2, c3, c4, c5, c6 = st.columns(6)

            c1.metric("Accuracy", f"{accuracy:.4f}")
            c2.metric("Precision", f"{precision:.4f}")
            c3.metric("Recall", f"{recall:.4f}")
            c4.metric("F1 Score", f"{f1:.4f}")

            if len(set(y_true)) == 2:
                roc_auc = roc_auc_score(y_true, probabilities)
                pr_auc = average_precision_score(y_true, probabilities)

                c5.metric("ROC-AUC", f"{roc_auc:.4f}")
                c6.metric("PR-AUC", f"{pr_auc:.4f}")
            else:
                c5.metric("ROC-AUC", "N/A")
                c6.metric("PR-AUC", "N/A")
                st.info("Both classes are required to calculate ROC-AUC.")

            # Confusion Matrix Visualization
            st.subheader("Confusion Matrix")

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            )

            fig, ax = plt.subplots(figsize=(7, 5))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Legitimate", "Fraud"],
                yticklabels=["Legitimate", "Fraud"],
                ax=ax
            )

            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Actual Label")
            ax.set_title("Confusion Matrix")

            st.pyplot(fig)
            plt.close(fig)

            # Classification Report
            st.subheader("Classification Report")

            report = classification_report(
                y_true,
                y_pred,
                labels=[0, 1],
                target_names=["Legitimate", "Fraud"],
                output_dict=True,
                zero_division=0
            )

            st.dataframe(
                pd.DataFrame(report).transpose()
            )

        else:
            st.info(
                "Upload a labeled test dataset containing "
                "the Class column to see model performance."
            )
