# Customer Churn Prediction

A machine learning project that predicts whether a bank customer will leave (churn).

## Dataset
Churn_Modelling.csv provided by CodSoft: 10,000 customers with demographic and account information. The target column is `Exited` (1 = churned, 0 = stayed). About 20% of customers churned. Not included in this repository; place the file in a `data/` folder to run the project.

## Approach
1. Dropped identifier columns (RowNumber, CustomerId, Surname)
2. One-hot encoded Geography and Gender
3. 80/20 train-test split, stratified to keep the churn ratio
4. Scaled features with StandardScaler (for Logistic Regression)
5. Trained Logistic Regression, Random Forest and Gradient Boosting (Logistic Regression and Random Forest use class_weight="balanced" to handle the imbalance)
6. Evaluated using precision, recall, F1 and ROC-AUC for the churn class, not just accuracy

## Results (churn class, test set)
| Model | ROC-AUC | Precision | Recall | F1 | Accuracy |
|-------|---------|-----------|--------|-----|----------|
| Logistic Regression | 0.7771 | 0.3872 | 0.7002 | 0.4987 | 71.35% |
| Random Forest | 0.8634 | 0.5624 | 0.7199 | 0.6315 | 82.90% |
| Gradient Boosting | 0.8708 | 0.7928 | 0.4889 | 0.6049 | 87.00% |

**Final model: Random Forest.** It has the best F1 score and catches about 72% of churning customers. Gradient Boosting has the highest ROC-AUC and precision, but it misses more than half of the churners, so it is better suited to cases where false alarms are costly.

## Key findings
Top predictors of churn (Random Forest feature importance): Age (0.32), NumOfProducts (0.22) and Balance (0.12).

## How to run
pip install -r requirements.txt
python churn_prediction.py