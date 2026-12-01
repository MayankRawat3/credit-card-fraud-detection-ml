\# Credit Card Fraud Detection Using Machine Learning



## 1\. Abstract



Credit card fraud is a major problem in digital financial transactions. This project develops a machine learning-based system to identify potentially fraudulent credit card transactions.



The project uses Python and machine learning algorithms to analyze transaction data, handle class imbalance, train classification models, and evaluate their performance. Logistic Regression, Decision Tree, and Random Forest models were implemented and compared. Random Forest hyperparameters were further optimized using randomized search.



A Streamlit web application was developed to allow users to upload transaction data, generate fraud predictions, view fraud probabilities, and download prediction results.



The final provisional model is a tuned Random Forest pipeline trained using the clean training dataset with SMOTE applied only during training.



## 2\. Introduction



Credit card fraud occurs when unauthorized transactions are made using another person's payment information.



Traditional rule-based systems may struggle to identify complex fraud patterns. Machine learning can learn patterns from historical transactions and classify new transactions as legitimate or fraudulent.



This project focuses on building and evaluating a machine learning system for binary classification of credit card transactions.



## 3\. Problem Statement



The dataset contains a very small proportion of fraudulent transactions compared with legitimate transactions. This class imbalance makes fraud detection difficult.



The objective is to develop a model that can identify fraudulent transactions while controlling false positives and false negatives.



## 4\. Project Objectives



\- Analyze the credit card transaction dataset.

\- Perform data cleaning and preprocessing.

\- Handle class imbalance using SMOTE.

\- Train multiple machine learning models.

\- Tune Random Forest hyperparameters.

\- Compare model performance using appropriate metrics.

\- Develop a reusable prediction pipeline.

\- Build a Streamlit-based prediction interface.



## 5\. Dataset Description



Dataset source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud



Original dataset details:



\- Total transactions: 284,807

\- Total columns: 31

\- Input features: 30

\- Target column: Class

\- Legitimate transactions: 284,315

\- Fraudulent transactions: 492



Feature description:



\- Time: Seconds elapsed between each transaction and the first transaction in the dataset.

\- V1 to V28: Anonymized numerical features obtained through PCA transformation.

\- Amount: Transaction amount.

\- Class: Target variable, where 0 represents legitimate and 1 represents fraud.



## 6\. Data Preprocessing



The following preprocessing operations were performed:



1\. Dataset inspection and validation.

2\. Duplicate-row analysis.

3\. Removal of duplicate rows for the clean experiment.

4\. Stratified training and testing split.

5\. Class imbalance analysis.

6\. Application of SMOTE only to the training data.



After duplicate removal:



\- Clean dataset: 283,726 transactions.

\- Training dataset: 226,980 transactions.

\- Testing dataset: 56,746 transactions.

\- Fraud cases in test data: 95.



SMOTE was applied only to training data. The test dataset was not resampled, preserving its original class distribution.



After SMOTE, the training dataset contained:



\- Legitimate transactions: 226,602

\- Fraudulent transactions: 226,602

\- Total training rows after resampling: 453,204



## 7\. Exploratory Data Analysis



Exploratory data analysis was performed to understand the dataset.



The analysis included:



\- Dataset dimensions and data types.

\- Fraud versus legitimate transaction distribution.

\- Missing-value inspection.

\- Duplicate-record analysis.

\- Feature distributions.

\- Transaction amount analysis.

\- Correlation and feature relationships.



The original dataset contained 1,081 duplicate rows. No missing values were found in the validated dataset.



## 8\. Feature Engineering



Additional features were explored to improve model performance:



\- Log\_Amount: Log-transformed transaction amount.

\- Time\_Hour: Time-derived hour feature.

\- Time\_Sin: Sine transformation of the time feature.

\- Time\_Cos: Cosine transformation of the time feature.



An additional Random Forest experiment was conducted using engineered features.



The time-derived features are experimental because the original Time column represents elapsed seconds, not verified real-world clock time.



## 9\. Machine Learning Algorithms



### 9.1 Logistic Regression



Logistic Regression was implemented as a baseline classification model. It estimates the probability that a transaction belongs to the fraud class.



### 9.2 Decision Tree



Decision Tree classifies transactions using a sequence of feature-based decisions.



### 9.3 Random Forest



Random Forest combines predictions from multiple decision trees. It was used to improve classification performance and handle complex feature relationships.



### 9.4 Tuned Random Forest



RandomizedSearchCV was used to search for improved Random Forest hyperparameters.



The search used:

\- A 50% sample of the clean training dataset.

\- Three-fold stratified cross-validation.

\- Average Precision as the optimization metric.

\- SMOTE inside the cross-validation pipeline.



The selected hyperparameters were:



\- n\_estimators: 150

\- max\_depth: 16

\- min\_samples\_split: 15

\- min\_samples\_leaf: 5

\- max\_features: sqrt

\- class\_weight: balanced\_subsample



The selected parameters were then used to train a final pipeline on the full clean training dataset.



## 10\. Model Evaluation Metrics



The models were evaluated using:



\- Accuracy: Overall proportion of correct predictions.

\- Precision: Proportion of predicted fraud cases that were actually fraud.

\- Recall: Proportion of actual fraud cases correctly detected.

\- F1-score: Harmonic mean of precision and recall.

\- ROC-AUC: Measures ranking performance across classification thresholds.

\- PR-AUC: Measures the precision-recall trade-off and is particularly useful for imbalanced classification.



## 11\. Final Model Results



The provisional selected model is the tuned Random Forest trained on the full clean training dataset.



Performance on the untouched clean test dataset:



| Metric | Result |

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



Interpretation:



\- True Negatives: 56,633

\- False Positives: 18

\- False Negatives: 20

\- True Positives: 75



The model correctly identified 75 of the 95 fraudulent transactions in the test dataset.



## 12\. Modular Machine Learning Pipeline



The project includes a modular implementation:



\- preprocess.py: Validates input data and separates features and target.

\- train.py: Trains and saves the Random Forest pipeline.

\- evaluate.py: Evaluates model performance.

\- predict.py: Generates predictions and fraud probabilities.



The trained pipeline includes SMOTE and Random Forest, allowing the training workflow to be reproduced.



## 13\. Streamlit Web Application



A Streamlit interface was developed for transaction prediction.



Main features:



1\. Upload transaction CSV files.

2\. Validate required input features.

3\. Predict fraudulent and legitimate transactions.

4\. Calculate fraud probabilities.

5\. Display fraud and legitimate transaction counts.

6\. Display evaluation metrics when actual labels are available.

7\. Show confusion matrix and classification report.

8\. Download prediction results as a CSV file.



## 14\. Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Imbalanced-learn

\- Matplotlib

\- Seaborn

\- Streamlit

\- Joblib

\- Jupyter Notebook



## 15\. Limitations



\- The dataset is historical and anonymized.

\- Results on a held-out dataset do not guarantee future performance.

\- Fraud detection involves a trade-off between false positives and false negatives.

\- The selected model is based on the current experimental comparison and a single clean holdout evaluation.

\- The time-derived engineered features require further validation before operational use.



## 16\. Future Scope



\- Evaluate the model on newer transaction datasets.

\- Monitor changes in fraud patterns and model performance.

\- Explore additional feature engineering.

\- Add model explainability using SHAP.

\- Experiment with alternative anomaly detection techniques.

\- Deploy the application to a cloud platform.

\- Introduce threshold selection based on real operational requirements.



## 17\. Conclusion



This project demonstrates a machine learning approach to credit card fraud detection using an imbalanced transaction dataset.



Multiple classification algorithms were implemented and evaluated. SMOTE was applied only to training data to address class imbalance while preserving the original test distribution.



The tuned Random Forest achieved a PR-AUC of 81.4646% and recall of 78.9474% on the clean test dataset. A modular prediction pipeline and Streamlit application were also implemented.



The project provides a foundation for further experimentation and improvement in machine learning-based fraud detection.



## 18\. References



1\. Kaggle â€“ Credit Card Fraud Detection Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

2\. Scikit-learn Documentation: https://scikit-learn.org/

3\. Imbalanced-learn Documentation: https://imbalanced-learn.org/

4\. Streamlit Documentation: https://docs.streamlit.io/

