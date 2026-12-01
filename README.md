# Credit Card Fraud Detection Using Machine Learning

A machine learning project that detects potentially fraudulent credit card transactions using classification algorithms and a Streamlit web application.

## Objectives
- Perform exploratory data analysis.
- Handle class imbalance using SMOTE on training data only.
- Train Logistic Regression, Decision Tree and Random Forest models.
- Tune Random Forest hyperparameters.
- Compare models using precision, recall, F1-score, ROC-AUC and PR-AUC.
- Build a reusable prediction pipeline.

## Dataset
Source: [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- Original records: 284,807
- Input features: 30
- Target: `Class` (0 = Legitimate, 1 = Fraud)
- Original fraud cases: 492

Download `creditcard.csv` from Kaggle and place it in the project root. The dataset is not included in this repository because of its size.

## Clean Experiment
- Duplicate rows removed.
- Stratified train-test split.
- Training records: 226,980
- Testing records: 56,746
- Test fraud cases: 95
- SMOTE applied only to training data.
- Original test distribution preserved.

## Machine Learning Models
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Hyperparameter-tuned Random Forest

## Selected Model

Provisional selection: Tuned Random Forest trained on the full clean training dataset.

| Metric | Test Score |
|---|---:|
| Accuracy | 99.9330% |
| Precision | 80.6452% |
| Recall | 78.9474% |
| F1-score | 79.7872% |
| ROC-AUC | 97.6167% |
| PR-AUC | 81.4646% |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,633 | 18 |
| Actual Fraud | 20 | 75 |

### Hyperparameters
- `n_estimators`: 150
- `max_depth`: 16
- `min_samples_split`: 15
- `min_samples_leaf`: 5
- `max_features`: sqrt
- `class_weight`: balanced_subsample

## Streamlit Application

Features:
- Upload transaction CSV files.
- Validate input features.
- Predict fraud and legitimate transactions.
- Display fraud probabilities and transaction counts.
- Show evaluation metrics when actual labels are available.
- Display confusion matrix and classification report.
- Download prediction results as CSV.

## Project Structure

```text
credit-card-fraud-detection-ml/
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── experiments/
├── reports/
│   └── figures/
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/MayankRawat3/credit-card-fraud-detection-ml.git
cd credit-card-fraud-detection-ml
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

## Train and Evaluate

```bash
python -m src.train
python -m src.evaluate
```

These commands require the clean experiment CSV files to be present.

## Technologies
Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn, Matplotlib, Seaborn, Streamlit and Joblib.

## Limitations
- The dataset is historical and anonymized.
- Holdout test performance does not guarantee future performance.
- Fraud detection thresholds affect false positives and false negatives.

## Future Improvements
- Evaluate on newer transaction data.
- Monitor model drift.
- Add SHAP-based explainability.
- Deploy the application online.

## Author
Mayank Rawat

## License
Refer to the repository's LICENSE file.