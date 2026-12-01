
# Final Model Selection Report

## Selected Model
Tuned Random Forest (Full Training Data)

## Dataset
- Clean training data: 226,980 transactions
- Test data: 56,746 transactions
- Test fraud cases: 95
- SMOTE applied only during training.

## Selected Hyperparameters
- n_estimators: 150
- max_depth: 16
- min_samples_split: 15
- min_samples_leaf: 5
- max_features: sqrt
- class_weight: balanced_subsample
- random_state: 42

## Test Performance
- Accuracy: 99.9330%
- Precision: 80.6452%
- Recall: 78.9474%
- F1 Score: 79.7872%
- ROC-AUC: 97.6167%
- PR-AUC: 81.4646%

## Confusion Matrix
| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56633 | 18 |
| Actual Fraud | 20 | 75 |

## Conclusion
The full-training tuned Random Forest is the provisional final candidate.
It provides the highest PR-AUC among the evaluated models while
maintaining a useful balance between precision and recall.

This is a single held-out test evaluation, not a guarantee of
performance on future real-world transactions.
