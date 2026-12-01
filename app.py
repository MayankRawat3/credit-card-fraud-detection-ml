import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)

from src.predict import predict_transactions
from src.preprocess import FEATURE_COLUMNS

# -------------------- CONFIGURATION --------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "modular_random_forest_pipeline.pkl"
DATASET_PATH = BASE_DIR / "creditcard.csv"
RESULTS_PATH = BASE_DIR / "experiments" / "final_model_selection" / "all_model_results.csv"
FIGURES_PATH = BASE_DIR / "reports" / "figures"

# -------------------- DATA LOADING --------------------

@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)

@st.cache_data
def load_model_results(path):
    return pd.read_csv(path)

# -------------------- SIDEBAR NAVIGATION --------------------

st.sidebar.title("💳 Fraud Detection")
st.sidebar.caption("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Data Analysis",
        "Model Performance",
        "Fraud Prediction",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.info("Final Year BTech Data Science Project")

# -------------------- HOME PAGE --------------------

if page == "Home":

    st.title("💳 Credit Card Fraud Detection System")
    st.write(
        "An intelligent machine learning system that identifies "
        "potentially fraudulent credit card transactions."
    )

    st.divider()

    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Transactions", "284,807")
    c2.metric("Fraud Transactions", "492")
    c3.metric("Input Features", "30")

    st.divider()

    st.subheader("Project Overview")

    st.write(
        """
        This project uses machine learning classification algorithms
        to distinguish fraudulent transactions from legitimate ones.

        The dataset is highly imbalanced. SMOTE is applied only to
        training data to address class imbalance. The test dataset
        retains its original distribution.
        """
    )

    st.subheader("Machine Learning Models")

    c1, c2, c3 = st.columns(3)
    c1.info("**Logistic Regression**\n\nBaseline classification model")
    c2.info("**Decision Tree**\n\nTree-based baseline model")
    c3.info("**Random Forest**\n\nSelected final model after tuning")

    st.subheader("Selected Model Performance")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", "99.93%")
    c2.metric("Precision", "80.65%")
    c3.metric("Recall", "78.95%")
    c4.metric("PR-AUC", "81.46%")

    st.caption(
        "Metrics are from the clean held-out test dataset."
    )

    st.success("Open Fraud Prediction from the sidebar to test transactions.")

# -------------------- DATA ANALYSIS PAGE --------------------

elif page == "Data Analysis":

    st.title("📊 Data Analysis")
    st.write("Explore the original credit card transaction dataset.")

    if not DATASET_PATH.exists():
        st.error(f"Dataset not found: {DATASET_PATH}")
        st.stop()

    with st.spinner("Loading dataset..."):
        df = load_dataset(str(DATASET_PATH))

    if "Class" not in df.columns:
        st.error("Dataset does not contain the Class column.")
        st.stop()

    total = len(df)
    fraud = int((df["Class"] == 1).sum())
    legitimate = int((df["Class"] == 0).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Legitimate Transactions", f"{legitimate:,}")
    c3.metric("Fraud Transactions", f"{fraud:,}")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), width="stretch")

    st.subheader("Dataset Information")
    c1, c2 = st.columns(2)
    c1.write(f"**Rows:** {df.shape[0]}")
    c1.write(f"**Columns:** {df.shape[1]}")
    c2.write(f"**Missing Values:** {int(df.isnull().sum().sum())}")
    c2.write(f"**Duplicate Rows:** {int(df.duplicated().sum())}")

    st.divider()

    st.subheader("Transaction Class Distribution")

    class_counts = df["Class"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(
        x=["Legitimate", "Fraud"],
        y=[class_counts.get(0, 0), class_counts.get(1, 0)],
        ax=ax
    )
    ax.set_ylabel("Number of Transactions")
    ax.set_xlabel("Transaction Class")
    ax.set_title("Legitimate vs Fraud Transactions")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Transaction Amount Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(
        data=df,
        x="Amount",
        hue="Class",
        bins=50,
        element="step",
        stat="count",
        common_norm=False,
        ax=ax
    )
    ax.set_title("Transaction Amount Distribution")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe().T, width="stretch")

# -------------------- MODEL PERFORMANCE PAGE --------------------

elif page == "Model Performance":

    st.title("📈 Model Performance")
    st.write("Compare trained models and inspect evaluation results.")

    if not RESULTS_PATH.exists():
        st.error("Model comparison results file not found.")
        st.stop()

    results = load_model_results(str(RESULTS_PATH))

    st.subheader("Model Comparison")
    st.dataframe(results, width="stretch")

    final_row = results[
        results["Experiment"] == "Full training tuned model"
    ]

    if not final_row.empty:

        selected = final_row.iloc[0]

        st.subheader("Selected Final Model")
        st.success(str(selected["Model"]))

        metric_columns = st.columns(6)

        metrics = [
            ("Accuracy", "Accuracy"),
            ("Precision", "Precision"),
            ("Recall", "Recall"),
            ("F1 Score", "F1 Score"),
            ("ROC-AUC", "ROC-AUC"),
            ("PR-AUC", "PR-AUC")
        ]

        for col, (label, field) in zip(metric_columns, metrics):
            col.metric(label, f"{float(selected[field]):.4f}")

    st.divider()

    st.subheader("Model Evaluation Visualizations")

    figures = [
        ("roc_curve_comparison.png", "ROC Curve Comparison"),
        ("precision_recall_curve_comparison.png", "Precision-Recall Curve Comparison"),
        ("engineered_feature_importance.png", "Engineered Feature Importance"),
        ("logistic_regression_confusion_matrix.png", "Logistic Regression Confusion Matrix"),
        ("decision_tree_confusion_matrix.png", "Decision Tree Confusion Matrix"),
        ("random_forest_confusion_matrix.png", "Initial Random Forest Confusion Matrix")
    ]

    for filename, title in figures:
        image_path = FIGURES_PATH / filename

        if image_path.exists():
            st.subheader(title)
            st.image(str(image_path), width="stretch")
        else:
            st.warning(f"Visualization not found: {filename}")

    st.subheader("Final Model Confusion Matrix")

    st.write(
        """
        | Actual / Predicted | Legitimate | Fraud |
        |---|---:|---:|
        | Legitimate | 56,633 | 18 |
        | Fraud | 20 | 75 |
        """
    )

# -------------------- FRAUD PREDICTION PAGE --------------------

elif page == "Fraud Prediction":

    st.title("🔍 Fraud Prediction")
    st.write("Upload a CSV file containing credit card transaction features.")

    if not MODEL_PATH.exists():
        st.error(f"Trained model not found: {MODEL_PATH}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload transaction CSV file",
        type=["csv"],
        key="prediction_upload"
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)
        except Exception as error:
            st.error(f"CSV reading failed: {error}")
            st.stop()

        if data.empty:
            st.error("Uploaded CSV file is empty.")
            st.stop()

        st.subheader("Uploaded Dataset")
        st.write("Dataset shape:", data.shape)
        st.dataframe(data.head(), width="stretch")

        actual_labels = None

        if "Class" in data.columns:
            actual_labels = data["Class"].copy()
            data = data.drop(columns=["Class"])

        missing_features = [
            col for col in FEATURE_COLUMNS if col not in data.columns
        ]

        if missing_features:
            st.error(f"Missing columns: {missing_features}")
            st.stop()

        data = data[FEATURE_COLUMNS]

        if data.isnull().any().any():
            st.error("Dataset contains missing values.")
            st.stop()

        if not all(
            pd.api.types.is_numeric_dtype(data[col])
            for col in FEATURE_COLUMNS
        ):
            st.error("All features must be numeric.")
            st.stop()

        if not np.isfinite(data.to_numpy()).all():
            st.error("Dataset contains infinite values.")
            st.stop()

        if actual_labels is not None:
            if (
                actual_labels.isnull().any()
                or not actual_labels.isin([0, 1]).all()
            ):
                st.error("Class column must contain only 0 and 1.")
                st.stop()

        if st.button("Detect Fraud", type="primary"):

            try:
                results = predict_transactions(
                    data,
                    model_path=str(MODEL_PATH)
                )
            except Exception as error:
                st.error(f"Prediction failed: {error}")
                st.stop()

            predictions = results["Prediction"].to_numpy()
            probabilities = results["Fraud_Probability"].to_numpy()

            st.subheader("Detection Results")

            fraud_count = int((predictions == 1).sum())
            legitimate_count = int((predictions == 0).sum())

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Transactions", len(results))
            c2.metric("Fraud Transactions", fraud_count)
            c3.metric("Legitimate Transactions", legitimate_count)

            st.dataframe(results, width="stretch")

            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Prediction Results",
                data=csv,
                file_name="fraud_predictions.csv",
                mime="text/csv"
            )

            if actual_labels is not None:

                y_true = actual_labels.to_numpy()
                y_pred = predictions

                st.header("Model Performance Evaluation")

                accuracy = accuracy_score(y_true, y_pred)
                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{accuracy:.4f}")
                c2.metric("Precision", f"{precision:.4f}")
                c3.metric("Recall", f"{recall:.4f}")
                c4.metric("F1 Score", f"{f1:.4f}")

                if len(np.unique(y_true)) == 2:
                    roc_auc = roc_auc_score(y_true, probabilities)
                    pr_auc = average_precision_score(y_true, probabilities)

                    c1, c2 = st.columns(2)
                    c1.metric("ROC-AUC", f"{roc_auc:.4f}")
                    c2.metric("PR-AUC", f"{pr_auc:.4f}")
                else:
                    st.info(
                        "Both classes are required to calculate ROC-AUC and PR-AUC."
                    )

                st.subheader("Confusion Matrix")

                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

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
                    pd.DataFrame(report).transpose(),
                    width="stretch"
                )

            else:
                st.info(
                    "Upload a labeled test dataset containing the Class "
                    "column to see evaluation metrics."
                )

# -------------------- ABOUT PROJECT PAGE --------------------

elif page == "About Project":

    st.title("ℹ️ About Project")

    st.subheader("Credit Card Fraud Detection Using Machine Learning")

    st.write(
        """
        This is a final-year BTech Computer Science and Engineering
        Data Science minor project.

        The objective is to detect potentially fraudulent credit card
        transactions using supervised machine learning algorithms.
        """
    )

    st.subheader("Technology Stack")

    technologies = [
        "Python",
        "Pandas and NumPy",
        "Scikit-learn",
        "Imbalanced-learn (SMOTE)",
        "Matplotlib and Seaborn",
        "Streamlit",
        "Joblib",
        "Git and GitHub"
    ]

    for technology in technologies:
        st.write(f"• {technology}")

    st.subheader("Project Workflow")

    st.write(
        """
        1. Dataset collection
        2. Data cleaning and preprocessing
        3. Exploratory Data Analysis
        4. Train-test split
        5. SMOTE on training data only
        6. Model training and comparison
        7. Hyperparameter tuning
        8. Final model selection
        9. Fraud prediction through Streamlit
        """
    )

    st.subheader("Final Model")
    st.write("Tuned Random Forest trained on the full clean training dataset.")

    st.subheader("Dataset")
    st.write(
        "Credit Card Fraud Detection dataset from the "
        "Machine Learning Group - ULB, available on Kaggle."
    )

    st.caption("Academic project — BTech CSE, Data Science Minor.")




